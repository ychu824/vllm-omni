# Evidence for vllm-project/vllm-omni#11310

Flux3 VAE encoder: keep only the current activation. Main = `4a11d2ad9`; PR = `4a11d2ad9` + the change (VAE file blob `0952cce0`; the PR's later commit only deletes comments, giving blob `dcfd188f` with identical code).

## Setup
- 1x NVIDIA A40 48 GB, ECC on (`total_memory` 47,699,722,240 B), driver 595.112.07; vllm 0.34.0 (torch 2.14.0+cu130, cuDNN 9.24.0).
- `black-forest-labs/flux-3-image-klein` at revision `3b767ff9b5261d71645e2ec49d87d298d955238d`, local package directory; bf16 VAE as the engine builds it; offline `Omni`, default engine settings.
- One image-to-image request per reference, `num_inference_steps=4`, seed 20261126, prompt "Turn the scene into a watercolor painting", batch 1, default output size. Each launch first runs a text-to-image warm-up (`W0`) and a text-to-image control (`T`).
- First set (`runs_1024_to_4080.jsonl`, probe `scripts/probe_s166.py`): launches `a1` main, `b1` PR, `b2` PR, `a2` main, each running `W0,T,R1,R2,R3,R4`.
- Second set (`runs_4096.jsonl`, probe `scripts/probe_s166b.py`): `a1` and `b1` ran `W0,T,R1,R2,R3,R4,RB`; `b2` and `a2` ran `W0,T,R4,RB`, so `RB` always ran right after `R4`. Only the `RB` rows are kept; the other rows repeat the first set. Probe options per launch are in the `installed` rows: `a1` saved the exact `VAE.encode` input (`S166_SAVE_ENCODE_INPUT=1`), `b2` and `a2` recorded an allocator trace (`S166_MEMHIST=1`). This probe also hashes the `VAE.encode` input and output and synchronizes after the call.
- Profiled launches (`kernels_4080_4096.jsonl`): `pa` main and `pb` PR ran `W0,R4,RB` with `S166_PROFILE_ENCODE=1` (CUDA kernel multiset of each encode). Their peaks, failed-allocation counts and encode hashes equal the unprofiled launches.
- References: `R1`..`R4` = 1024x1024, 2048x2048, 3024x4032, 4080x4080; `RB` = 4096x4096 (names are HxW).

## Files
- `inputs/`: the conditioning references, upscaled from the repo's 1024x1024 asset `tests/assets/qwen_image_edit/qwen_image_edit_2511_test2.png` by `scripts/make_inputs.py` (LANCZOS). `manifest.json` holds the sha256 of the file bytes (a regenerated PNG can differ in bytes with identical pixels); `photo_1024.pt` in it was not used by these runs and is not bundled.
- `images/`: each side's generated image from launches `a1` (main) and `b1` (PR).
- `runs/runs_1024_to_4080.jsonl`: every row of the first set (`record` = `requests` or `probe`).
- `runs/runs_4096.jsonl`: the second set's `RB` rows, plus `reference_encode` rows: the exact engine inputs of the 4080x4080 and 4096x4096 requests, each re-encoded on both sides in a fresh process with no other allocation (`scripts/g1_cell_s166b.py --mode ref`).
- `runs/kernels_4080_4096.jsonl`: the profiled launches' `R4` and `RB` rows, including `encode_kernels`.
- `scripts/g2_launch.py`: the driver; it imports `probe.py` from its own directory, so copy the probe version you want to that name. `scripts/verify_bundle.py` checks the images and inputs below.

```bash
python scripts/make_inputs.py tests/assets/qwen_image_edit/qwen_image_edit_2511_test2.png inputs/
python scripts/g2_launch.py --arm A --launch a1 --model <package_dir> --inputs inputs/ --out out/ --workloads W0,T,R1,R2,R3,R4
python scripts/verify_bundle.py .
```

## Reading the rows
- Peak allocated per request = `mem.max_alloc` of the `engine_sample` probe row minus `mem.alloc` of the `request_entry` row (non-dummy rows of the same workload). The PR tables add back the resident allocation at request entry.
- Peak reserved = `engine_peak_memory_mb` of the `requests` row (the engine's own `max_memory_reserved` sample). The probe calls `torch.cuda.empty_cache()` before each request, so every request starts from the same pool.
- E2E = `e2e_s` of the `requests` row. VAE encode phase = `t` of the `encode_ref` `phase_exit` probe row minus its `phase_entry` row, in `runs_4096.jsonl` only (the first probe does not synchronize inside the phase).
- Bitwise equality = equal sha256: `encode_output` rows hash the encoded latent's bytes; `image_sha256` hashes the output image's RGB pixel bytes (`verify_bundle.py` recomputes it from the PNGs).
- Failed cuDNN workspace allocations = `ooms_delta` of the `encode_ref` `phase_exit` row (second probe only).
