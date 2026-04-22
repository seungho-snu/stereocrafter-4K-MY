
<div align="center">
<h2>StereoCrafter: Diffusion-based Generation of Long and High-fidelity Stereoscopic 3D from Monocular Videos</h2>

Sijie Zhao*&emsp;
Wenbo Hu*&emsp;
Xiaodong Cun*&emsp;
Yong Zhang&dagger;&emsp;
Xiaoyu Li&dagger;&emsp;<br>
Zhe Kong&emsp;
Xiangjun Gao&emsp;
Muyao Niu&emsp;
Ying Shan

&emsp;* equal contribution &emsp; &dagger; corresponding author 

<h3>Tencent AI Lab&emsp;&emsp;ARC Lab, Tencent PCG</h3>

<a href='https://arxiv.org/abs/2409.07447'><img src='https://img.shields.io/badge/arXiv-PDF-a92225'></a> &emsp;
<a href='https://stereocrafter.github.io/'><img src='https://img.shields.io/badge/Project_Page-Page-64fefe' alt='Project Page'></a> &emsp;
<a href='https://huggingface.co/TencentARC/StereoCrafter'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-yellow'></a>
</div>

> 🆕 **This fork (`stereocrafter-4K`) adds two modes on top of the upstream TencentARC/StereoCrafter:**
> 1. **Batch processing** — both stages on one video or every video in a folder with one command. See [⚡ Batch Inference](#-batch-inference).
> 2. **Hi-res Fusion Mode (4K SBS)** — 4K input → half-width SBS 3840×2160 via asymmetric-resolution pipeline (4K geometry + 1920 diffusion + alpha-feather fusion). See [🆕 Hi-res Fusion (4K)](#-hi-res-fusion-4k) below.
>
> The rest of this README is unchanged from upstream.

## 💡 Abstract

We propose a novel framework to convert any 2D videos to immersive stereoscopic 3D ones that can be viewed on different display devices, like 3D Glasses, Apple Vision Pro and 3D Display. It can be applied to various video sources, such as movies, vlogs, 3D cartoons, and AIGC videos.

![teaser](assets/teaser.jpg)

## 📣 News
- `2024/12/27` We released our inference code and model weights.
- `2024/09/11` We submitted our technical report on arXiv and released our project page.

## 🎞️ Showcases
Here we show some examples of input videos and their corresponding stereo outputs in Anaglyph 3D format.
<div align="center">
    <img src="assets/demo.gif">
</div>


## 🛠️ Installation

#### 1. Set up the environment
We run our code on Python 3.8 and Cuda 11.8.
You can use Anaconda or Docker to build this basic environment.

#### 2. Clone the repo
```bash
# use --recursive to clone the dependent submodules
git clone --recursive https://github.com/TencentARC/StereoCrafter
cd StereoCrafter
```

#### 3. Install the requirements
```bash
pip install -r requirements.txt
```


#### 4. Install customized 'Forward-Warp' package for forward splatting
```
cd ./dependency/Forward-Warp
chmod a+x install.sh
./install.sh
```


## 📦 Model Weights

#### 1. Download the [SVD img2vid model](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1) for the image encoder and VAE.

```bash
# in StereoCrafter project root directory
mkdir weights
cd ./weights
git lfs install
git clone https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1
```

#### 2. Download the [DepthCrafter model](https://huggingface.co/tencent/DepthCrafter) for the video depth estimation.
```bash
git clone https://huggingface.co/tencent/DepthCrafter
```

#### 3. Download the [StereoCrafter model](https://huggingface.co/TencentARC/StereoCrafter) for the stereo video generation.
```bash
git clone https://huggingface.co/TencentARC/StereoCrafter
```


## 🔄 Inference

Script:

```bash
# in StereoCrafter project root directory
sh run_inference.sh
```

There are two main steps in this script for generating stereo video.

#### 1. Depth-Based Video Splatting Using the Video Depth from DepthCrafter
Execute the following command:
```bash
python depth_splatting_inference.py --pre_trained_path [PATH] --unet_path [PATH]
                                    --input_video_path [PATH] --output_video_path [PATH]
```
Arguments:
- `--pre_trained_path`: Path to the SVD img2vid model weights (e.g., `./weights/stable-video-diffusion-img2vid-xt-1-1`).
- `--unet_path`: Path to the DepthCrafter model weights (e.g., `./weights/DepthCrafter`).
- `--input_video_path`: Path to the input video (e.g., `./source_video/camel.mp4`).
- `--output_video_path`: Path to the output video (e.g., `./outputs/camel_splatting_results.mp4`).
- `--max_disp`: Parameter controlling the maximum disparity between the generated right video and the input left video. Default value is `20` pixels.

The first step generates a video grid with input video, visualized depth map, occlusion mask, and splatting right video, as shown below:

<img src="assets/camel_splatting_results.jpg" alt="camel_splatting_results" width="800"/> 

#### 2. Stereo Video Inpainting of the Splatting Video
Execute the following command:
```bash
python inpainting_inference.py --pre_trained_path [PATH] --unet_path [PATH]
                               --input_video_path [PATH] --save_dir [PATH]
```
Arguments:
- `--pre_trained_path`: Path to the SVD img2vid model weights (e.g., `./weights/stable-video-diffusion-img2vid-xt-1-1`).
- `--unet_path`: Path to the StereoCrafter model weights (e.g., `./weights/StereoCrafter`).
- `--input_video_path`: Path to the splatting video result generated by the first stage (e.g., `./outputs/camel_splatting_results.mp4`).
- `--save_dir`: Directory for the output stereo video (e.g., `./outputs`).
- `--tile_num`: The number of tiles in width and height dimensions for tiled processing, which allows for handling high resolution input without requiring more GPU memory. The default value is `1` (1 $\times$ 1 tile). For input videos with a resolution of 2K or higher, you could use more tiles to avoid running out of memory.

The stereo video inpainting generates the stereo video result in side-by-side format and anaglyph 3D format, as shown below:

<img src="assets/camel_sbs.jpg" alt="camel_sbs" width="800"/> 

<img src="assets/camel_anaglyph.jpg" alt="camel_anaglyph" width="400"/>

## ⚡ Batch Inference

This fork adds two scripts for running **both stages** of StereoCrafter on a single video or every video in a folder with one command. Install environment, dependencies, and model weights as described above first — the batch scripts call the same `depth_splatting_inference.py` and `inpainting_inference.py` underneath.

### Quick start

```bash
# Option 1 — Shell wrapper. Simple; reloads models per video.
bash batch_run.sh ./source_video ./outputs 2

# With stronger 3D (larger IPD). 4th arg = max_disp (default 20.0).
bash batch_run.sh ./source_video ./outputs 2 30.0

# Option 2 — Python driver. Models loaded once; faster for many videos.
python batch_inference.py --input_path ./source_video --save_dir ./outputs --tile_num 2

# With custom IPD
python batch_inference.py --input_path ./source_video --tile_num 2 --max_disp 30.0
```

A single file works the same way:

```bash
bash batch_run.sh ./source_video/camel.mp4 ./outputs 2 30.0
python batch_inference.py --input_path ./source_video/camel.mp4 --tile_num 2 --max_disp 30.0
```

Non-default `tile_num` / `max_disp` values are encoded into output filenames (e.g. `camel_md30_splatting_results.mp4`), so running the same video with different parameters doesn't overwrite previous outputs. Defaults (`tile_num=2`, `max_disp=20.0`) produce unsuffixed filenames. Both scripts skip videos whose final `*_inpainting_results_sbs.mp4` already exists, so they are safe to re-run after a crash.

### Which script to use

|                          | `batch_run.sh`                       | `batch_inference.py`                |
| ------------------------ | ------------------------------------ | ----------------------------------- |
| Model loading            | Once per video                       | Once total                          |
| Speed (many videos)      | Slower (load overhead)               | Faster                              |
| Upstream code changes    | None (just wraps existing scripts)   | Imports upstream functions          |
| Best for                 | A few videos, minimal setup          | Larger batches, production runs     |

### Output files

For an input `foo.mp4`, both scripts produce the following files in `save_dir`:

| File                                    | Content                                                            |
| --------------------------------------- | ------------------------------------------------------------------ |
| `foo_splatting_results.mp4`             | Stage 1 output: 2×2 grid (left / depth-vis / mask / warped right). |
| `foo_inpainting_results_sbs.mp4`        | Final side-by-side stereo (left ∥ right).                          |
| `foo_inpainting_results_anaglyph.mp4`   | Red-cyan anaglyph for quick preview with paper 3D glasses.         |

### `batch_inference.py` arguments

| Argument                | Default                                                         | Purpose                                                   |
| ----------------------- | --------------------------------------------------------------- | --------------------------------------------------------- |
| `--input_path`          | *(required)*                                                    | Video file or folder of videos.                           |
| `--save_dir`            | `./outputs`                                                     | Where results go.                                         |
| `--pre_trained_path`    | `./weights/stable-video-diffusion-img2vid-xt-1-1`               | SVD image encoder & VAE.                                  |
| `--depthcrafter_path`   | `./weights/DepthCrafter`                                        | DepthCrafter weights (Stage 1).                           |
| `--stereocrafter_path`  | `./weights/StereoCrafter`                                       | StereoCrafter weights (Stage 2).                          |
| `--tile_num`            | `2`                                                             | Spatial tiles for Stage 2 (`1` for ≤1080p, `3–4` for 4K). |
| `--frames_chunk`        | `23`                                                            | Stage 2 temporal window (SVD limit: 25).                  |
| `--overlap`             | `3`                                                             | Stage 2 temporal overlap between rounds.                  |
| `--max_disp`            | `20.0`                                                          | Stage 1 disparity scale (pixel). Larger = stronger 3D / wider IPD. |
| `--process_length`      | `-1`                                                            | Limit frames per video (`-1` = all frames).               |
| `--splatting_batch_size`| `10`                                                            | Stage 1 GPU batch size.                                   |
| `--skip_existing`       | `True`                                                          | Skip videos whose final SBS output already exists.        |

### Common troubleshooting

- **Output only covers part of the frame** — Stage 2 expects the 2×2 grid from Stage 1. The batch scripts run both stages automatically, so this should not happen unless you manually passed the raw video to `inpainting_inference.py`.
- **`FATAL: kernel ... built for sm50` on H100** — the installed xformers wheel was built without sm_90. Easiest fix: disable xformers and let torch 2.0+ fall back to SDPA.
  ```bash
  export XFORMERS_DISABLED=1
  ```
- **OOM at high resolution** — raise `--tile_num` (2 for 1080p, 3 for 2K, 4 for 4K).
- **Rows/columns trimmed from output** — Stage 2 crops to the nearest 128-multiple. Pre-resize to 128-aligned dimensions (e.g. 1920×1024 instead of 1920×1080) to avoid this.

For the full write-up, see [BATCH_USAGE.md](./BATCH_USAGE.md).

## 🤝 Acknowledgements

We would like to express our gratitude to the following open-source projects:
- [Stable Video Diffusion](https://github.com/Stability-AI/generative-models): A latent diffusion model trained to generate video clips from an image or text conditioning.
- [DepthCrafter](https://github.com/Tencent/DepthCrafter): A novel method to generate temporally consistent depth sequences from videos.


## 🆕 Hi-res Fusion (4K)

Standard StereoCrafter works best at ≤1920 long-side. Running a raw 4K input through the normal Stage 1 → Stage 2 pipeline hits a wall: UNet latent-tile dim mismatch at `tile_num=4`, OOM or SDPA batch limits at `tile_num=2`. You end up either downsampling the whole input to 1920 (losing 4K detail) or needing heavy code changes.

Hi-res Fusion solves this by running geometry and diffusion at **different resolutions** and fusing the results:

```
4K input  →  DepthCrafter @ depth_res (1920 default)  →  depth upsampled to 4K
            │
            ├──  4K forward warp        →  4K right view (sharp, has holes)
            │                                 + 4K occlusion mask
            │
            ├──  downsample to 1920 grid  →  StereoCrafter Stage 2
            │                                 →  1920 right view (smooth, no holes)
            │                                 →  bicubic upsample to 4K
            │
            └──  alpha-feather fusion:
                 soft = dilate+blur(mask)
                 fused = soft * inpaint_4k + (1 - soft) * warped_4k
                                 ↓
                 half-width SBS 3840×2160 (each eye downsampled horizontally to 1920)
```

### Quick start

Single video:
```bash
bash run_hires_fusion.sh /path/to/video_4k.mp4
```

Batch (entire folder of videos):
```bash
bash batch_hires_fusion.sh /path/to/videos_4k/
```

Output: `./outputs_hires_fusion/<stem>_final_sbs_halfwidth.mp4` (3840×2160, half-width SBS).

### 3-stage split architecture

The pipeline is split into three independent Python scripts, each invoked as its own OS process by the shell wrapper. The reason is GPU context handling: on shared/exclusive-compute GPUs (e.g. some supercomputer queues) a single long-running Python process holding a CUDA context can prevent its own child subprocesses from allocating GPU memory, producing `CUDA error: CUDA-capable device(s) is/are busy or unavailable`. Putting each stage in its own process and letting it exit fully solves this.

| Script | Work | GPU? |
|---|---|---|
| `stage12_depth_splat.py` | DepthCrafter @ depth_res → bicubic up to 4K → 4K forward warp | Yes (~20-30 GB) |
| `stage3_grid_inpaint.py` | Compose 2×2 grid at 1920 → call StereoCrafter `inpainting_inference.py` as subprocess | Yes (~30 GB for child) |
| `stage456_fusion_sbs.py` | Upsample inpaint 1920→4K → alpha-feather fuse → half-width SBS | No (pure numpy/cv2) |

Each script writes standardized intermediate files so you can re-run any single stage independently:

```bash
# Re-run just stage 456 with different feather params after stage 3 succeeded
bash run_hires_fusion.sh video.mp4 --only_stage 456 \
    --dilate_size 7 --blur_sigma 10
```

### Intermediate files

Each stage writes an mp4 so you can re-run only what failed:
- `<stem>_stage2_4k_warped.mp4` — 4K splat, holes present, detail preserved
- `<stem>_stage2_4k_mask.mp4` — 4K occlusion mask
- `<stem>_stage2_depthvis.mp4` — 4K depth visualization (needed by Stage 3 grid)
- `<stem>_stage2_meta.txt` — H/W/fps/N recorded for downstream stages
- `<stem>_stage3_1920_grid.mp4` — downsampled 2×2 grid input to Stage 2
- `<stem>_stage3_1920_grid_inpainting_results_sbs.mp4` — Stage 2 output (1920)
- `<stem>_stage3_stderr.log` — full stderr from the StereoCrafter subprocess
- `<stem>_stage5_4k_fused_right.mp4` — 4K fused right eye (sharp + hole-free)
- `<stem>_final_sbs_halfwidth.mp4` — **final output**

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--depth_res N` | 1920 | DepthCrafter long-side. 1280/1024 for more headroom. |
| `--max_disp N` | 20.0 | Horizontal disparity scale |
| `--tile_num N` | 2 | StereoCrafter Stage 2 tile count (2 is validated) |
| `--upscale_method` | `bicubic` | 1920 → 4K upsample. `lanczos` alternative. |
| `--dilate_size N` | 5 | Feather: mask dilation kernel |
| `--blur_ksize N` | 21 | Feather: Gaussian kernel (must be odd) |
| `--blur_sigma N` | 7.0 | Feather: Gaussian sigma |
| `--process_length N` | -1 | Limit frame count for quick tests |
| `--only_stage N` | 0 | Run only one stage (`12` / `3` / `456`). Default `0` = all |

Non-default values are encoded in filenames (`_md30_dr1280_uplan`) so parameter sweeps don't clobber each other.

### Batch options (`batch_hires_fusion.sh` only)

| Flag | Default | Meaning |
|------|---------|---------|
| `--per_video BOOL` | `true` | `true` = process each video fully (stage 1-2 → 3 → 4-6) before moving to the next. `false` = stage-grouped (all videos through stage 1-2, then all through stage 3, then all through stage 4-6). |
| `--stop_on_error BOOL` | `false` | If `true`, abort the whole batch on the first failure. |

Per-video is the default because you get a finished SBS output for each
video as soon as that video completes, which makes long batches easier
to monitor and lets you spot-check quality early. Stage-grouped can be
useful when you want predictable GPU peak usage across a large batch.

### Why does this help?

- **Detail**: 4K splatted right view keeps the sharpness of the 4K input. Per-pixel forward warp isn't downsample-limited.
- **Hole filling**: StereoCrafter Stage 2 does what it does best — filling occluded regions at its native resolution (1920).
- **Consistency**: A single DepthCrafter pass (at `depth_res`) produces one depth video; splat at 4K and down-sampled version for Stage 2 share the same geometry exactly, so the inpainted and warped regions match at the mask boundary.
- **Output fidelity**: Half-width SBS 3840×2160 matches the 4K container and is widely supported by 3D TVs and VR devices.

### Known caveats

- DepthCrafter has practical memory limits — `depth_res=1920` is already aggressive. If you see OOM, drop to `1280` or `1024`.
- The baseline fusion is alpha feathering; the seam may still be visible in extreme cases (large disparities + high-frequency texture at hole boundary). Frequency-aware fusion is planned as a follow-up.
- Ensure the input's native resolution is actually close to 4K. Feeding a 1080p-upscaled "fake 4K" source just means more compute for no detail gain.


## 📚 Citation

```bibtex
@article{zhao2024stereocrafter,
  title={Stereocrafter: Diffusion-based generation of long and high-fidelity stereoscopic 3d from monocular videos},
  author={Zhao, Sijie and Hu, Wenbo and Cun, Xiaodong and Zhang, Yong and Li, Xiaoyu and Kong, Zhe and Gao, Xiangjun and Niu, Muyao and Shan, Ying},
  journal={arXiv preprint arXiv:2409.07447},
  year={2024}
}
```
