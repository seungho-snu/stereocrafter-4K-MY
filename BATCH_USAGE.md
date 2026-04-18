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
# Process all videos in ./source_video, default output_dir=./outputs, tile_num=2
sh batch_run.sh ./source_video

# Custom output dir and tile_num
sh batch_run.sh ./source_video ./outputs 2

# Single file still works
sh batch_run.sh ./source_video/camel.mp4 ./outputs 2
```

### Behavior

- Accepts file extensions: `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`
  (case-insensitive).
- If `<name>_inpainting_results_sbs.mp4` already exists in the output dir,
  that video is skipped — the script is safe to re-run after a crash.
- If `<name>_splatting_results.mp4` exists, Stage 1 is skipped and only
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
| `--tile_num` | `2` | Spatial tile count for high-res (`2` works for 1080p, try `3–4` for 4K). |
| `--frames_chunk` | `23` | Stage 2 temporal window size (SVD limit: 25). |
| `--overlap` | `3` | Temporal overlap between Stage 2 rounds. |
| `--max_disp` | `20.0` | Stage 1 disparity scale. |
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

## Output files

For an input `foo.mp4`, both scripts produce the same files in `save_dir`:

| File | Content |
|------|---------|
| `foo_splatting_results.mp4` | 2×2 grid produced by Stage 1 (left / depth-vis / mask / warped right). This is the input to Stage 2. |
| `foo_inpainting_results_sbs.mp4` | Final side-by-side stereo (left ∥ right). |
| `foo_inpainting_results_anaglyph.mp4` | Red-cyan anaglyph for quick preview with paper glasses. |

## Troubleshooting

- **Result only covers part of the frame** — you probably passed the
  original video directly into `inpainting_inference.py`. Stage 2 expects
  the 2×2 grid from Stage 1. Always run Stage 1 first (or use the batch
  scripts which do this automatically).
- **`FATAL: kernel ... built for sm50` on H100** — xformers wheel was built
  without sm_90. Either disable xformers (`export XFORMERS_DISABLED=1`,
  torch 2.0+ falls back to SDPA) or install an xformers build that
  includes sm_90 (e.g. `xformers==0.0.22` matched to your torch+cu118).
- **OOM at high resolution** — increase `--tile_num` (3 or 4 for 4K).
- **Dimensions not divisible by 128** — Stage 2 crops the bottom/right
  edges to the nearest 128-multiple of half the input dimensions. If this
  trims too much, pre-resize your videos to 128-aligned dimensions (e.g.
  1920×1024 instead of 1920×1080).
