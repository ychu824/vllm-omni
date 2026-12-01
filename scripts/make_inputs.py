"""s166: build the reference images and the G1 photo tensor from one repo photo (LANCZOS)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
img = Image.open(src).convert("RGB")
manifest = {"source": str(src), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "files": {}}
for h, w in [(1024, 1024), (2048, 2048), (3024, 4032), (4080, 4080), (4096, 4096)]:
    f = out / f"ref_{h}x{w}.png"
    img.resize((w, h), Image.Resampling.LANCZOS).save(f)
    manifest["files"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
arr = np.asarray(img.resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
torch.save(t, out / "photo_1024.pt")
manifest["files"]["photo_1024.pt"] = hashlib.sha256((out / "photo_1024.pt").read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(manifest))
