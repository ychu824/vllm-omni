"""s166 G2: one engine launch running the workload list in order, with the passive probe.

Usage: g2_launch.py --arm A|B --launch TAG --model DIR --inputs DIR --out DIR --workloads W0,T,R1,...
Writes probe rows to OUT/probe_TAG.jsonl and one summary row per workload to OUT/requests_TAG.jsonl.
"""
import argparse
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=["A", "B"])
p.add_argument("--launch", required=True)
p.add_argument("--model", required=True)
p.add_argument("--inputs", required=True)
p.add_argument("--out", required=True)
p.add_argument("--workloads", required=True)
p.add_argument("--steps", type=int, default=4)
p.add_argument("--seed", type=int, default=20261126)
p.add_argument("--request-timeout", type=int, default=1800)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from probe import DUMMY_ID, Probe  # noqa: E402

probe = Probe(str(out / f"probe_{args.launch}.jsonl"), str(out / "tensors"), args.launch)
probe.install()  # before Omni(): the engine runs inline in this process on one GPU

from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs  # noqa: E402
from vllm_omni.entrypoints.omni import Omni  # noqa: E402
from vllm_omni.inputs.data import OmniDiffusionSamplingParams  # noqa: E402
from vllm_omni.model_extras.registry import build_image_to_image_prompt  # noqa: E402

PROMPT = "Turn the scene into a watercolor painting"
T2I_PROMPT = "A fox sitting in a sunlit forest, watercolor"
SIZES = {"R1": (1024, 1024), "R2": (2048, 2048), "R3": (3024, 4032), "R4": (4080, 4080), "RB": (4096, 4096)}

summ = open(out / f"requests_{args.launch}.jsonl", "a", buffering=1)


def emit(**kw):
    kw.update({"launch": args.launch, "arm": args.arm, "t": time.time()})
    summ.write(json.dumps(kw) + "\n")


class Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise Timeout(f"request exceeded {args.request_timeout} s")


signal.signal(signal.SIGALRM, _alarm)

t0 = time.time()
probe.workload = "startup"
omni = Omni(model=args.model)
emit(workload="startup", status="OK", startup_s=round(time.time() - t0, 1))

for wl in args.workloads.split(","):
    probe.workload = wl
    if wl in ("W0", "T"):
        prompt = {"prompt": T2I_PROMPT}
        ref_sha = None
    else:
        h, w = SIZES[wl]
        path = Path(args.inputs) / f"ref_{h}x{w}.png"
        img = Image.open(path).convert("RGB")
        assert img.size == (w, h), (img.size, (w, h))
        ref_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        prompt = build_image_to_image_prompt("Flux3Pipeline", PROMPT, None, img)
    params = OmniDiffusionSamplingParams(
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
        seed=args.seed,
        num_inference_steps=args.steps,
    )
    rec = {"workload": wl, "ref_sha256": ref_sha}
    t1 = time.time()
    signal.alarm(args.request_timeout)
    try:
        outputs = omni.generate(prompt, sampling_params_list=[params])
        signal.alarm(0)
        rec["e2e_s"] = round(time.time() - t1, 3)
        images = extract_images_from_outputs(outputs)
        peak = None
        for o in outputs:
            for obj in (o, getattr(o, "request_output", None)):
                if obj is not None and getattr(obj, "peak_memory_mb", None) is not None:
                    peak = obj.peak_memory_mb
        rec["engine_peak_memory_mb"] = peak
        if images:
            ip = out / "images" / f"{args.launch}_{wl}.png"
            ip.parent.mkdir(exist_ok=True)
            images[0].save(ip)
            rec["image_sha256"] = hashlib.sha256(images[0].tobytes()).hexdigest()
            rec["image_size"] = list(images[0].size)
        rec["status"] = "OK" if images else "NO_IMAGE"
    except BaseException as exc:  # classify everything; keep going if the engine survives
        signal.alarm(0)
        rec["e2e_s"] = round(time.time() - t1, 3)
        msg = f"{type(exc).__name__}: {str(exc)[:800]}"
        memish = isinstance(exc, torch.OutOfMemoryError) or any(
            s in msg for s in ("out of memory", "OutOfMemory", "unable to find an engine", "CUDNN_STATUS_ALLOC",
                               "CUBLAS_STATUS_ALLOC", "Allocation"))
        rec.update(status="OOM_CLASS" if memish else ("TIMEOUT" if isinstance(exc, Timeout) else "ERROR"),
                   error=msg, traceback=traceback.format_exc()[-3000:], mem_at_failure=Probe.mem())
        if isinstance(exc, KeyboardInterrupt):
            emit(**rec)
            raise
    emit(**rec)
    probe.fused_count()

probe.workload = "shutdown"
emit(workload="done", status="OK", total_s=round(time.time() - t0, 1), dummy_id=DUMMY_ID)
