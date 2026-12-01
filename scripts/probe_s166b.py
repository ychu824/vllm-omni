"""s166 G2 passive probe: patched into the driver process before Omni() (inline engine on one GPU).

Never calls torch.cuda.reset_peak_memory_stats. Records, per request (keyed by request_id):
  - entry/exit of DiffusionModelRunner._execute_request_list (after sync + gc + empty_cache, applied
    identically in both arms so the engine's reserved number is per-request),
  - the allocated/reserved floor at the engine's own reset (platform.reset_peak_memory_stats wrapped read-only),
  - the engine's own peak sample (_sample_peak_memory_mb wrapped read-only),
  - running max_memory_allocated at entry/exit of the pipeline phases,
  - encode-output hashes and tensors, effective step count, fused GN-SiLU call count,
  - the arm-evidence line at the first encode, re-emitted at the first non-dummy request.
"""
import gc
import hashlib
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

DUMMY_ID = "dummy_req_id"  # vllm_omni.diffusion.request.DUMMY_DIFFUSION_REQUEST_ID (asserted at install)
# s166b opt-in flags (both off = the s166 probe plus per-phase OOM/retry counters)
NO_EMPTY_CACHE = os.environ.get("S166_NO_EMPTY_CACHE") == "1"  # Part C: keep the pool across requests
PROFILE_ENCODE = os.environ.get("S166_PROFILE_ENCODE") == "1"  # Part B: CUDA kernel multiset of each encode
MEMHIST = os.environ.get("S166_MEMHIST") == "1"  # allocator trace around each non-dummy VAE.encode
SAVE_ENCODE_INPUT = os.environ.get("S166_SAVE_ENCODE_INPUT") == "1"  # save the exact VAE.encode input tensor


def _counters():
    st = torch.cuda.memory_stats()
    return {"ooms": st.get("num_ooms", 0), "retries": st.get("num_alloc_retries", 0)}


def _tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def memhist_start():
    try:
        torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python",
                                                 max_entries=1_000_000, clear_history=True)
    except TypeError:
        torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python", max_entries=1_000_000)


def memhist_stop():
    """Summarise the allocator trace: ordered alloc sizes (sha + count), oom entries, large-size counts."""
    try:
        snap = torch.cuda.memory._snapshot()
        traces = snap["device_traces"][torch.cuda.current_device()]
        allocs = [int(e["size"]) for e in traces if e.get("action") == "alloc"]
        ooms = [{"size": int(e.get("size", 0)), "device_free": int(e.get("device_free", -1))}
                for e in traces if e.get("action") == "oom"]
        big = {}
        for s in allocs:
            if s >= 256 * 2**20:
                big[str(s)] = big.get(str(s), 0) + 1
        actions = {}
        for e in traces:
            actions[e.get("action")] = actions.get(e.get("action"), 0) + 1
        return {"alloc_seq_sha256": hashlib.sha256(json.dumps(allocs).encode()).hexdigest(), "n_alloc": len(allocs),
                "oom_entries": ooms, "big_alloc_counts": big, "action_counts": actions, "n_trace": len(traces)}
    except Exception as exc:  # recorded, never breaks the request
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)


class Probe:
    def __init__(self, out_jsonl: str, save_dir: str, launch: str):
        self.out = open(out_jsonl, "a", buffering=1)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.launch = launch
        self.req_ids: list[str] = []
        self.workload = None
        self.fused = 0
        self.evidence_done = False
        self.evidence_nondummy_done = False
        self.cupti_ready = False

    # ------------------------------------------------------------------
    def emit(self, kind, **kw):
        row = {"kind": kind, "launch": self.launch, "workload": self.workload, "req_ids": list(self.req_ids),
               "dummy": any(r == DUMMY_ID for r in self.req_ids), "t": time.time(), "pid": os.getpid(),
               "thread": threading.current_thread().name}
        row.update(kw)
        self.out.write(json.dumps(row) + "\n")

    @staticmethod
    def mem():
        free, total = torch.cuda.mem_get_info()
        st = torch.cuda.memory_stats()
        return {"alloc": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
                "max_alloc": torch.cuda.max_memory_allocated(), "max_reserved": torch.cuda.max_memory_reserved(),
                "free": free, "total": total, "num_alloc_retries": st.get("num_alloc_retries", 0),
                "num_ooms": st.get("num_ooms", 0)}

    # ------------------------------------------------------------------
    def install(self):
        import vllm_omni
        import vllm_omni.diffusion.models.flux3.flux3_image_vae as fvae
        import vllm_omni.diffusion.models.flux3.pipeline_flux3 as pf
        import vllm_omni.diffusion.worker.diffusion_model_runner as rmod
        from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID

        assert DUMMY_DIFFUSION_REQUEST_ID == DUMMY_ID, DUMMY_DIFFUSION_REQUEST_ID
        probe = self
        self._fvae, self._vllm_omni = fvae, vllm_omni

        # fused GN-SiLU counter on the name the VAE module resolves at call time
        orig_fused = fvae.fused_group_norm_silu

        def counting_fused(*a, **k):
            probe.fused += 1
            return orig_fused(*a, **k)

        fvae.fused_group_norm_silu = counting_fused

        # runner: request-list entry/exit
        Runner = rmod.DiffusionModelRunner
        orig_exec = Runner._execute_request_list

        def exec_wrapper(runner_self, reqs, *a, **k):
            probe.req_ids = [r.request_id for r in reqs]
            torch.cuda.synchronize()
            gc.collect()
            if not NO_EMPTY_CACHE:
                torch.cuda.empty_cache()  # experiment-only: makes the engine's reserved number per-request
            entry = probe.mem()
            probe.emit("request_entry", mem=entry, record_name=k.get("record_name"), empty_cache=not NO_EMPTY_CACHE)
            try:
                out = orig_exec(runner_self, reqs, *a, **k)
            except BaseException as exc:
                probe.emit("request_error", mem=probe.mem(), error=f"{type(exc).__name__}: {str(exc)[:500]}")
                raise
            probe.emit("request_exit", mem=probe.mem())
            return out

        Runner._execute_request_list = exec_wrapper

        # engine's own reset: read-only wrapper records the floor
        plat = rmod.current_omni_platform
        orig_reset = plat.reset_peak_memory_stats

        def reset_wrapper(*a, **k):
            probe.emit("engine_reset", mem=probe.mem())
            return orig_reset(*a, **k)

        plat.reset_peak_memory_stats = reset_wrapper

        # engine's own peak sample
        orig_sample = Runner._sample_peak_memory_mb

        def sample_wrapper(runner_self):
            m = probe.mem()
            val = orig_sample(runner_self)
            probe.emit("engine_sample", mem=m, peak_memory_mb=val)
            return val

        Runner._sample_peak_memory_mb = sample_wrapper

        # pipeline phases: running max only, never reset
        P = pf.Flux3Pipeline

        def phase(name, fn, post=None):
            def wrapper(pipe_self, *a, **k):
                c0 = _counters()
                probe.emit("phase_entry", phase=name, max_alloc=torch.cuda.max_memory_allocated(),
                           alloc=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), **c0)
                if name == "diffuse":
                    bound = inspect.signature(fn).bind(pipe_self, *a, **k)
                    ts = bound.arguments["timesteps"]
                    probe.emit("steps", effective_steps=int(len(ts) - 1))
                if name == "encode_ref":
                    probe.evidence(pipe_self)
                dummy = any(r == DUMMY_ID for r in probe.req_ids)
                if name == "encode_ref" and PROFILE_ENCODE and not dummy:
                    if not probe.cupti_ready:  # throwaway profile so CUPTI init is not paid inside the measured encode
                        f0 = torch.cuda.mem_get_info()[0]
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
                            (torch.ones(8, device="cuda") + 1).sum().item()
                        probe.emit("cupti_init", free_before=f0, free_after=torch.cuda.mem_get_info()[0])
                        probe.cupti_ready = True
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                        out = fn(pipe_self, *a, **k)
                        torch.cuda.synchronize()
                    kern = {}
                    for e in prof.key_averages():
                        if e.device_type == torch.autograd.DeviceType.CUDA:
                            kern[e.key] = e.count
                    probe.emit("encode_kernels", kernel_multiset=kern)
                else:
                    out = fn(pipe_self, *a, **k)
                c1 = _counters()
                probe.emit("phase_exit", phase=name, max_alloc=torch.cuda.max_memory_allocated(),
                           alloc=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), **c1,
                           ooms_delta=c1["ooms"] - c0["ooms"], retries_delta=c1["retries"] - c0["retries"])
                if post is not None:
                    post(out)
                return out

            return wrapper

        def save_latents(out):
            hashes, shapes = [], []
            for i, t in enumerate(out):
                tc = t.detach().contiguous().cpu()
                hashes.append(hashlib.sha256(tc.view(torch.uint8).numpy().tobytes()).hexdigest())
                shapes.append(list(tc.shape))
                if not any(r == DUMMY_ID for r in probe.req_ids):
                    torch.save(tc, probe.save_dir / f"enc_{probe.launch}_{probe.workload}_{i}.pt")
            probe.emit("encode_output", sha256=hashes, shapes=shapes)

        P._encode_text_branch = phase("text", P._encode_text_branch)
        P._encode_cond_images = phase("encode_ref", P._encode_cond_images, post=save_latents)
        P._diffuse_flow_map = phase("diffuse", P._diffuse_flow_map)
        P._decode_image = phase("decode", P._decode_image)

        # the per-reference VAE.encode call (what _encode_cond_images runs): memory at entry/exit, input sha,
        # optional input save and allocator trace
        V = fvae.Flux3ImageVAE
        orig_encode = V.encode

        def encode_wrapper(vae_self, image, *a, **k):
            dummy = any(r == DUMMY_ID for r in probe.req_ids)
            if dummy:
                return orig_encode(vae_self, image, *a, **k)
            c0 = _counters()
            m0 = probe.mem()
            in_sha = _tensor_sha(image)
            if SAVE_ENCODE_INPUT:
                torch.save(image.detach().cpu(), probe.save_dir / f"encin_{probe.launch}_{probe.workload}.pt")
            if MEMHIST:
                memhist_start()
            out = orig_encode(vae_self, image, *a, **k)
            torch.cuda.synchronize()
            hist = memhist_stop() if MEMHIST else None
            c1 = _counters()
            probe.emit("vae_encode", mem_entry=m0, mem_exit=probe.mem(), input_sha256=in_sha,
                       input_shape=list(image.shape), input_dtype=str(image.dtype), output_sha256=_tensor_sha(out),
                       ooms_delta=c1["ooms"] - c0["ooms"], retries_delta=c1["retries"] - c0["retries"], memhist=hist)
            return out

        V.encode = encode_wrapper
        self.emit("installed", vllm_omni_file=vllm_omni.__file__, no_empty_cache=NO_EMPTY_CACHE,
                  profile_encode=PROFILE_ENCODE, memhist=MEMHIST, save_encode_input=SAVE_ENCODE_INPUT,
                  python=os.path.realpath(sys.executable), sys_prefix=sys.prefix, torch_file=torch.__file__)

    def evidence(self, pipe):
        dummy = any(r == DUMMY_ID for r in self.req_ids)
        if self.evidence_done and (dummy or self.evidence_nondummy_done):
            return
        fvae = self._fvae
        src = inspect.getsourcefile(fvae.Encoder)
        try:
            from vllm.triton_utils import HAS_TRITON
        except Exception as exc:
            HAS_TRITON = f"import failed: {exc!r}"
        ev = {
            "vllm_omni_file": self._vllm_omni.__file__,
            "vae_source": src,
            "vae_source_sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest(),
            "hs_in_encoder_forward": "hs" in fvae.Encoder.forward.__code__.co_varnames,
            "vae_dtype": str(pipe.vae.dtype),
            "cudnn": {"version": torch.backends.cudnn.version(), "enabled": torch.backends.cudnn.enabled,
                      "benchmark": torch.backends.cudnn.benchmark,
                      "deterministic": torch.backends.cudnn.deterministic,
                      "allow_tf32": torch.backends.cudnn.allow_tf32},
            "matmul_precision": torch.get_float32_matmul_precision(),
            "allocator_backend": torch.cuda.get_allocator_backend(),
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
            "has_triton": HAS_TRITON,
            "fused_calls_so_far": self.fused,
            "enforce_eager": getattr(pipe.od_config, "enforce_eager", None),
            "od_dtype": str(getattr(pipe.od_config, "dtype", None)),
            "flow_map": getattr(pipe, "_flow_map", None),
            "default_steps": getattr(pipe, "_default_num_inference_steps", None),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "total_memory": torch.cuda.get_device_properties(0).total_memory,
        }
        self.emit("evidence", evidence=ev)
        self.evidence_done = True
        if not dummy:
            self.evidence_nondummy_done = True

    def fused_count(self):
        self.emit("fused_count", fused_calls=self.fused)
