"""Check the bundle: output image pixels vs run records, input files vs manifest.

  python scripts/verify_bundle.py <bundle_dir>    (needs Pillow)
"""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
records = {}
for name in ("runs_1024_to_4080.jsonl", "runs_4096.jsonl"):
    for line in open(root / "runs" / name):
        row = json.loads(line)
        if row.get("record") == "requests" and row.get("image_sha256"):
            records[(name, row["launch"], row["workload"])] = row["image_sha256"]
sizes = {"1024x1024": "R1", "2048x2048": "R2", "3024x4032": "R3", "4080x4080": "R4", "4096x4096": "RB"}
ok = True
for size, workload in sizes.items():
    name = "runs_4096.jsonl" if workload == "RB" else "runs_1024_to_4080.jsonl"
    for side, launch in (("main", "a1"), ("pr", "b1")):
        img = Image.open(root / "images" / f"output_{size}_{side}.png").convert("RGB")
        match = hashlib.sha256(img.tobytes()).hexdigest() == records[(name, launch, workload)]
        ok &= match
        print(f"output_{size}_{side}.png {img.size}: pixel sha256 matches {name} {launch}/{workload}: {match}")
manifest = json.load(open(root / "inputs" / "manifest.json"))["files"]
for name, digest in manifest.items():
    path = root / "inputs" / name
    if not path.exists():
        print(f"{name}: not bundled")
        continue
    match = hashlib.sha256(path.read_bytes()).hexdigest() == digest
    ok &= match
    print(f"{name}: file sha256 matches manifest: {match}")
sys.exit(0 if ok else 1)
