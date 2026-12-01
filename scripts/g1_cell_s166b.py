"""s166b G1 cells (fresh process each). Nothing aborts except a caught exception; every outcome is recorded.

  ref:   g1_cell.py --mode ref --arm A|B --input ENCIN.pt --ae AE --out DIR
         plain cold encode of an exact engine VAE.encode input (Part R); hash of the vae.encode output.
  sweep: g1_cell.py --mode sweep --arm A|B --h H --w W --offset-gib X --target-free E --ref REF.pt --ae AE --out DIR
         Part D: a throwaway 256x256 encode (loads cuDNN/cuBLAS), then an untouched uint8 ballast so that device
         free (after empty_cache) = E + X GiB, topped up once; cold encode (allocator trace) and warm encode.
Prints one JSON line.
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import threading
import traceback
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["ref", "sweep"])
p.add_argument("--arm", required=True, choices=["A", "B"])
p.add_argument("--h", type=int, default=0)
p.add_argument("--w", type=int, default=0)
p.add_argument("--offset-gib", type=float, default=0.0)
p.add_argument("--target-free", type=int, default=0)
p.add_argument("--ref", default="")
p.add_argument("--input", default="")
p.add_argument("--ae", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
GiB = 2**30
MiB = 2**20
MiB2 = 2 * MiB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vllm_omni  # noqa: E402
import vllm_omni.diffusion.models.flux3.flux3_image_vae as fvae  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from probe import memhist_start, memhist_stop  # noqa: E402

FUSED = {"n": 0}
_orig_fused = fvae.fused_group_norm_silu


def _counting_fused(*a, **k):
    FUSED["n"] += 1
    return _orig_fused(*a, **k)


fvae.fused_group_norm_silu = _counting_fused


def counters():
    st = torch.cuda.memory_stats()
    return st.get("num_ooms", 0), st.get("num_alloc_retries", 0)


def memstate():
    free, total = torch.cuda.mem_get_info()
    res, alloc = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    return {"free": free, "reserved": res, "alloc": alloc, "tail": res - alloc, "non_torch": total - free - res}


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(z, ref):
    zc = z.detach().cpu()
    if ref is None:
        return {}
    if zc.shape != ref.shape:
        return {"equal_ref": False, "shape": list(zc.shape)}
    return {"equal_ref": bool(torch.equal(zc, ref)), "n_diff": int((zc != ref).sum()),
            "max_abs_diff": float((zc.float() - ref.float()).abs().max())}


def one_encode(vae, x, ref, hist=False):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    a0 = torch.cuda.memory_allocated()
    o0, r0 = counters()
    rec = {"mem_before": memstate()}
    if hist:
        memhist_start()
    try:
        z = vae.encode(x)
        torch.cuda.synchronize()
        o1, r1 = counters()
        rec.update(status="OK", peak_alloc_bytes=torch.cuda.max_memory_allocated() - a0,
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), ooms_delta=o1 - o0, retries_delta=r1 - r0,
                   sha256=sha(z), **compare(z, ref))
    except Exception as exc:
        z = None
        o1, r1 = counters()
        rec.update(status="OOM" if isinstance(exc, torch.OutOfMemoryError) else "ERROR",
                   error=f"{type(exc).__name__}: {str(exc)[:400]}", ooms_delta=o1 - o0, retries_delta=r1 - r0,
                   mem_at_failure=memstate())
    if hist:
        rec["memhist"] = memhist_stop()
    rec["mem_after"] = memstate()
    return z, rec


rec = {"exp": "s166b-G1", "mode": args.mode, "arm_expected": args.arm, "h": args.h, "w": args.w,
       "offset_gib": args.offset_gib, "target_free_base": args.target_free}
try:
    vae = fvae.Flux3ImageVAE(device="cuda", dtype=torch.bfloat16)
    sd = load_file(args.ae)
    vae._model.load_state_dict(sd, strict=True)
    vae._model.eval()
    del sd
    torch.cuda.synchronize()
    src = inspect.getsourcefile(fvae.Encoder)
    ev = {"vllm_omni_file": vllm_omni.__file__, "vae_source_sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest(),
          "hs_in_encoder_forward": "hs" in fvae.Encoder.forward.__code__.co_varnames, "vae_dtype": str(vae.dtype),
          "python": os.path.realpath(sys.executable), "sys_prefix": sys.prefix, "torch": torch.__version__,
          "torch_file": torch.__file__, "cudnn": torch.backends.cudnn.version(),
          "cudnn_benchmark": torch.backends.cudnn.benchmark, "device": torch.cuda.get_device_name(0),
          "pid": os.getpid(), "thread": threading.current_thread().name}
    rec["evidence"] = ev
    if ev["hs_in_encoder_forward"] != (args.arm == "A") or ev["vae_dtype"] != "torch.bfloat16":
        rec["status"] = "ARM_MISMATCH"
        print(json.dumps(rec), flush=True)
        sys.exit(3)

    if args.mode == "ref":
        x = torch.load(args.input).to(device="cuda", dtype=torch.bfloat16)
        rec.update(input=args.input, input_sha256=sha(x), input_shape=list(x.shape))
        z, rec["cold"] = one_encode(vae, x, None)
        if z is not None:
            torch.save(z.cpu(), out_dir / f"ref_{args.arm}_{Path(args.input).stem}.pt")
        rec["status"] = "OK" if rec["cold"]["status"] == "OK" and FUSED["n"] > 0 else "FAILED"
        print(json.dumps(rec), flush=True)
        sys.exit(0)

    # sweep
    tag = f"{args.arm}_{args.h}x{args.w}_off{args.offset_gib:+.2f}"
    ref = torch.load(args.ref)
    rec["ref_sha256"] = sha(ref)
    g = torch.Generator().manual_seed(1234)  # same input as s166 g1_cell.make_input
    x = torch.randn(1, 3, args.h, args.w, generator=g).tanh().to(device="cuda", dtype=torch.bfloat16)
    gw = torch.Generator().manual_seed(99)
    xw = torch.randn(1, 3, 256, 256, generator=gw).tanh().to(device="cuda", dtype=torch.bfloat16)
    vae.encode(xw)  # throwaway: loads cuDNN/cuBLAS handles and kernels before calibration (other plan keys)
    del xw
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    rec["mem_after_warmup"] = memstate()
    target = args.target_free + int(args.offset_gib * GiB)
    ballast = []
    for _ in range(2):  # first sizing plus one top-up
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        nb = (torch.cuda.mem_get_info()[0] - target) // MiB2 * MiB2
        if nb <= 0:
            break
        ballast.append(torch.empty(nb, dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    m = memstate()
    rec.update(target_free=target, ballast_bytes=sum(b.numel() for b in ballast), mem_after_ballast=m,
               calib_error_bytes=m["free"] - target)
    calib_ok = abs(m["free"] - target) <= 4 * MiB
    z_cold, cold = one_encode(vae, x, ref, hist=True)
    z_warm, warm = one_encode(vae, x, ref)
    rec.update(cold=cold, warm=warm)
    if z_cold is not None:
        torch.save(z_cold.cpu(), out_dir / f"latent_cold_{tag}.pt")
    if z_warm is not None and z_cold is not None:
        rec["warm_equals_cold"] = bool(torch.equal(z_cold, z_warm))
    if not calib_ok:
        cls = "CALIB_MISS"
    elif cold["status"] != "OK":
        cls = "FAILED"
    elif cold["ooms_delta"] > 0:
        cls = "FALLBACK"
    elif not cold["equal_ref"] or rec.get("warm_equals_cold") is False:
        cls = "NONREPRODUCIBLE"
    else:
        cls = "CLEAN" if cold["retries_delta"] == 0 else "RETRY_ONLY"
    rec["cell_class"] = cls
    rec["fused_calls"] = FUSED["n"]
    rec["status"] = "OK" if FUSED["n"] > 0 else "NO_FUSED_CALLS"
except Exception as exc:
    rec["status"] = "ERROR"
    rec["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
    rec["traceback"] = traceback.format_exc()[-2000:]
print(json.dumps(rec), flush=True)
