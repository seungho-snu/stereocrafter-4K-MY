# StereoCrafter Batch Processing

This fork of [TencentARC/StereoCrafter](https://github.com/TencentARC/StereoCrafter)
adds two scripts for processing **one video or an entire folder of videos**
in a single invocation.

> Everything else in the repository is identical to the upstream project.
> Follow the original [README.md](./README.md) for environment setup and
> weight downloads first.

---

## 1. `batch_run.sh` — simple shell wrapper

Loops over every video file in a folder and runs the existing
`depth_splatting_inference.py` + `inpainting_inference.py` sequentially.
Models are reloaded per video (simple but some overhead).

### Usage

```bash
# Process all videos in ./source_video, defaults (tile_num=2, max_disp=20.0)
bash batch_run.sh ./source_video

# Custom output dir and tile_num
bash batch_run.sh ./source_video ./outputs 2

# Custom IPD — 4th positional arg is max_disp
bash batch_run.sh ./source_video ./outputs 2 30.0

# Single file still works
bash batch_run.sh ./source_video/camel.mp4 ./outputs 2 30.0
```

Positional arg order: `<input> [output_dir] [tile_num] [max_disp]`.

> Use `bash` (not `sh`). On Ubuntu/Debian, `/bin/sh` is `dash`, which does not
> support the bash array syntax this script uses. `bash batch_run.sh …` or
> `./batch_run.sh …` (via the `#!/bin/bash` shebang) both work.

### Behavior

- Accepts file extensions: `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`
  (case-insensitive).
- Non-default `tile_num` / `max_disp` values are encoded into output filenames
  as `_tnN` / `_mdX` so different parameter runs don't overwrite each other.
  See the [Filename suffixes](#filename-suffixes) section below.
- If `<stem>_inpainting_results_sbs.mp4` already exists in the output dir,
  that video is skipped — the script is safe to re-run after a crash.
- If `<stem>_splatting_results.mp4` exists, Stage 1 is skipped and only
  Stage 2 runs.

### When to use

- You only have a handful of videos.
- You want the simplest possible integration with the upstream code
  (no Python-level changes).

---

## 2. `batch_inference.py` — models loaded once

Python driver that loads **DepthCrafter** once and the **StereoCrafter
inpainting pipeline** once, then runs both stages on every input video.
Much faster than `batch_run.sh` when processing many videos.

### Usage

```bash
# Folder
python batch_inference.py \
    --input_path ./source_video \
    --save_dir ./outputs \
    --tile_num 2

# Single file
python batch_inference.py \
    --input_path ./source_video/camel.mp4 \
    --save_dir ./outputs \
    --tile_num 2

# Stronger 3D (larger IPD)
python batch_inference.py \
    --input_path ./source_video \
    --tile_num 2 \
    --max_disp 30.0

# Override weight paths
python batch_inference.py \
    --input_path ./source_video \
    --pre_trained_path   ./weights/stable-video-diffusion-img2vid-xt-1-1 \
    --depthcrafter_path  ./weights/DepthCrafter \
    --stereocrafter_path ./weights/StereoCrafter \
    --tile_num 2
```

### Key arguments

| Arg | Default | Purpose |
|-----|---------|---------|
| `--input_path` | — | Video file **or** folder of videos. |
| `--save_dir` | `./outputs` | Where results go. |
| `--tile_num` | `2` | Spatial tile count for Stage 2 (`2` optimal for 1080p, try `3–4` for 4K). |
| `--max_disp` | `20.0` | Stage 1 disparity scale (pixel). Larger = stronger 3D / wider IPD. |
| `--frames_chunk` | `23` | Stage 2 temporal window size (SVD limit: 25). |
| `--overlap` | `3` | Temporal overlap between Stage 2 rounds. |
| `--process_length` | `-1` | Limit frames per video (`-1` = no limit). |
| `--splatting_batch_size` | `10` | Stage 1 GPU batch size. |
| `--skip_existing` | `True` | Skip videos with an existing final SBS output. |

### Behavior

1. Scans `input_path`, builds a job list, decides per-video whether Stage 1
   and/or Stage 2 is needed based on what's already in `save_dir`.
2. If any video needs Stage 1 → load DepthCrafter, run Stage 1 for all such
   videos, then free the model from VRAM.
3. Load the StereoCrafter inpainting pipeline, run Stage 2 for every video
   that doesn't have a final SBS output yet.
4. `torch.cuda.empty_cache()` is called between videos to reduce
   fragmentation.

### When to use

- You have many videos (> ~5).
- You want predictable wall-clock time (model-load overhead paid once, not
  per video).

---

## Filename suffixes

Both scripts encode **non-default** `tile_num` / `max_disp` values into the
output filename stem so different runs on the same input don't overwrite each
other. Defaults are clean.

Format:
- `max_disp ≠ 20.0` → `_md<value>` (integer trailing `.0` is stripped)
- `tile_num ≠ 2` → `_tn<value>`
- Both in this order: `_md<value>_tn<value>`

Examples for input `camel.mp4`:

| tile_num | max_disp | Output stem | Splatting file |
|:--------:|:--------:|:----------- |:-------------- |
| 2 | 20.0 | `camel` | `camel_splatting_results.mp4` |
| 2 | 30.0 | `camel_md30` | `camel_md30_splatting_results.mp4` |
| 3 | 20.0 | `camel_tn3` | `camel_tn3_splatting_results.mp4` |
| 4 | 30.0 | `camel_md30_tn4` | `camel_md30_tn4_splatting_results.mp4` |
| 2 | 22.5 | `camel_md22.5` | `camel_md22.5_splatting_results.mp4` |

The Stage 2 output (`*_inpainting_results_sbs.mp4`, `*_inpainting_results_anaglyph.mp4`)
follows the same stem automatically because `inpainting_inference.py` derives
its filenames from its input.

This makes IPD sweeps / tile comparisons easy:

```bash
for disp in 15 20 25 30 35; do
    bash batch_run.sh ./source_video/camel.mp4 ./outputs 2 $disp
done
# -> camel_md15_*, camel_*, camel_md25_*, camel_md30_*, camel_md35_*
#    (camel_* = md20 default, no suffix)
```

---

## Output files

For input `foo.mp4` with defaults, both scripts produce three files in `save_dir`:

| File | Content |
|------|---------|
| `foo_splatting_results.mp4` | 2×2 grid produced by Stage 1 (left / depth-vis / mask / warped right). Input to Stage 2. |
| `foo_inpainting_results_sbs.mp4` | Final side-by-side stereo (left ∥ right). |
| `foo_inpainting_results_anaglyph.mp4` | Red-cyan anaglyph for quick preview with paper glasses. |

With non-default parameters, `foo` is replaced by the suffixed stem
(e.g. `foo_md30_tn4_splatting_results.mp4`).

---

## Troubleshooting

- **Result only covers part of the frame** — you probably passed the
  original video directly into `inpainting_inference.py`. Stage 2 expects
  the 2×2 grid from Stage 1. Always run Stage 1 first (or use the batch
  scripts which do this automatically).

- **`FATAL: kernel ... built for sm50` on H100** — xformers wheel was built
  without sm_90. Either disable xformers (`export XFORMERS_DISABLED=1`,
  torch 2.0+ falls back to SDPA) or install an xformers build that
  includes sm_90 (e.g. `xformers==0.0.22` matched to your torch+cu118).

- **`Sizes of tensors must match … Expected N but got N-1` in UNet** —
  dimension-mismatch in Stage 2 skip connections. Cause: after the 128-multiple
  crop and tile split, the per-tile latent is not a multiple of 64, so the
  3-level UNet down/up path desyncs by 1 pixel. Fixes:
  - 1080p → use `--tile_num 2` (tile 576×1024 = SVD training res). `tile_num 4`
    fails here.
  - 720p → use `--tile_num 1`.
  - In general, pre-pad the input to 64-multiple dimensions with ffmpeg:
    ```bash
    ffmpeg -i in.mp4 -vf "pad=1920:1088:0:4:black" padded.mp4   # 1080 -> 1088
    ffmpeg -i in.mp4 -vf "pad=1280:768:0:24:black"  padded.mp4   # 720  -> 768
    ```

- **OOM at high resolution** — raise `--tile_num`. For 4K use `3` or `4`.

- **Dimensions not divisible by 128** — Stage 2 crops the bottom/right edges
  to the nearest 128-multiple of half the input dimensions. If this trims
  too much, pre-resize your videos to 128-aligned dimensions (e.g.
  1920×1024 instead of 1920×1080) or pre-pad as shown above.
