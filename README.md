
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
4K input  →  depth model @ depth_res  →  depth upsampled to 4K
            │   (DepthCrafter / DAv2 / external — see --depth_model)
            │                              (optional: --depth_dilate_size)
            │
            ├──  4K forward warp        →  4K right view (sharp, has holes)
            │                                 + 4K occlusion mask
            │
            ├──  downsample to 1920 grid  →  StereoCrafter Stage 2
            │                                 →  1920 right view (smooth, no holes)
            │                                 →  bicubic upsample to 4K
            │
            └──  alpha-feather fusion:
                 binary mask
                   → cv2.dilate (--mask_dilate_size, default 5)        # pre-blur
                   → GaussianBlur (--blur_ksize 21, --blur_sigma 7)    # ramp
                   → cv2.dilate float (--soft_mask_dilate_size, default 0)  # post-blur
                   → soft fusion weight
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
| `stage12_depth_splat.py` | DepthCrafter @ depth_res → bicubic up to 4K → optional depth dilation → 4K forward warp | Yes (~20-30 GB) |
| `stage12_depth_v2.py` | Same as above but with **pluggable depth source** (`--depth_model`); used when you select DAv2 or an external depth file | Yes |
| `stage3_grid_inpaint.py` | Compose 2×2 grid at 1920 → call StereoCrafter `inpainting_inference.py` as subprocess | Yes (~30 GB for child) |
| `stage456_fusion_sbs.py` | Upsample inpaint 1920→4K → alpha-feather fuse → half-width SBS | No (pure numpy/cv2) |

Each script writes standardized intermediate files so you can re-run any single stage independently:

```bash
# Re-run just stage 456 with different feather params after stage 3 succeeded
bash run_hires_fusion.sh video.mp4 --only_stage 456 \
    --mask_dilate_size 7 --blur_sigma 10
```

### Depth-model selection (`--depth_model`)

The depth source is pluggable. `run_hires_fusion.sh --depth_model NAME` chooses one of three backends; non-default backends route Stage 1-2 through `stage12_depth_v2.py` and tag every output filename with a `_dm{name}` suffix bit so different backends do not clobber each other's outputs.

| `--depth_model` | Stage 1-2 entry | Suffix bit | Notes |
|---|---|---|---|
| `depthcrafter` (default) | `stage12_depth_splat.py` | _(none)_ | Frozen original path. Filenames are byte-identical to pre-feature outputs, so existing cached files are reused. |
| `dav2` | `stage12_depth_v2.py` | `_dmdav2{s\|b\|l\|g}` | Per-frame Depth Anything V2. Two backends via `--dav2_backend`: `native` (default; submodule + local `.pth`) or `hf` (HuggingFace transformers, auto-download). |
| `external` | `stage12_depth_v2.py` | `_dmext_{stem}` | Read pre-computed depth from `--depth_path` (`.npz` with key `'depth'`, or directory of `.npy` / `.png` per-frame files). For metric-depth sources (e.g. Depth Pro), pass `--invert_depth True`. |

Examples:

```bash
# DAv2-large via the native submodule path (default backend = native)
bash run_hires_fusion.sh video.mp4 --depth_model dav2 --dav2_size large \
    --temporal_sigma 1.5

# DAv2-giant via HuggingFace (no submodule needed)
bash run_hires_fusion.sh video.mp4 --depth_model dav2 --dav2_size giant \
    --dav2_backend hf --temporal_sigma 1.5

# External depth from a pre-computed .npz
bash run_hires_fusion.sh video.mp4 --depth_model external \
    --depth_path ./depths/marigold.npz --temporal_sigma 1.0
```

Key flags shared by `dav2` and `external`:

| Flag | Default | Notes |
|---|---|---|
| `--temporal_sigma N` | `0.0` | Gaussian smoothing along the time axis after upsample-to-4K. Per-frame depth estimators flicker; `1.5` is a good starting point for DAv2. DepthCrafter is already temporally coherent and ignores this flag. |

DAv2-specific flags:

| Flag | Default | Notes |
|---|---|---|
| `--dav2_size {small\|base\|large\|giant}` | `large` | ViT encoder. Quality vs. speed: `vits` < `vitb` < `vitl` ≪ `vitg`. |
| `--dav2_backend {native\|hf}` | `native` | `native` reads from `dependency/Depth-Anything-V2` submodule + `weights/depth_anything_v2_<enc>.pth`. `hf` uses `transformers.pipeline("depth-estimation", "depth-anything/Depth-Anything-V2-{Size}-hf")` and auto-downloads. |
| `--dav2_checkpoint PATH` | `weights/depth_anything_v2_<enc>.pth` | Override path for native backend. |
| `--dav2_input_size N` | `1078` (= 14×77) | **Short-side** target, mirroring DAv2 official `--image-size`. The long side is scaled proportionally and both are snapped to multiples of 14 (ViT patch size). Default 1078 matches 1080p input almost exactly (1078×1918) and downsamples 4K input by 2× (also 1078×1918). |

External-specific flags:

| Flag | Default | Notes |
|---|---|---|
| `--depth_path PATH` | _required_ | `.npz` file (key `'depth'`, shape `(N, h, w)`) **or** directory of per-frame `.npy` / `.png` files (sorted lexically). 16-bit PNGs are auto-detected. |
| `--invert_depth BOOL` | `False` | Set `True` if your source uses metric depth (closer = smaller). Pipeline is internally inverse-depth (closer = larger). |

#### One-time setup for `dav2 --dav2_backend native`

```bash
# 1. Pull the submodule
git submodule update --init dependency/Depth-Anything-V2

# 2. Download the checkpoint(s) you want into ./weights/
#    (URL pattern: https://huggingface.co/depth-anything/Depth-Anything-V2-{Size}/resolve/main/depth_anything_v2_{enc}.pth)
mkdir -p weights
wget -O weights/depth_anything_v2_vitl.pth \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth
```

For the HF backend just `pip install transformers` and the model is fetched on first call into the standard HuggingFace cache.

### Intermediate files

Each stage writes an mp4 so you can re-run only what failed:

| File | Content |
|---|---|
| `<stem>_stage2_4k_warped.mp4` | 4K splat, holes present, detail preserved |
| `<stem>_stage2_4k_mask.mp4` | 4K occlusion mask (post-dilation if `--depth_dilate_size > 0`) |
| `<stem>_stage2_depthvis.mp4` | 4K depth visualization (needed by Stage 3 grid) |
| `<stem>_stage2_meta.txt` | H/W/fps/N recorded for downstream stages |
| `<stem>_stage3_1920_grid.mp4` | downsampled 2×2 grid input to Stage 2 |
| `<stem>_stage3_1920_grid_inpainting_results_sbs.mp4` | Stage 2 output (1920) |
| `<stem>_stage3_stderr.log` | full stderr from the StereoCrafter subprocess |
| `<stem>_stage5_4k_fused_right.mp4` | 4K fused right eye (sharp + hole-free) |
| `<stem>_final_sbs_halfwidth.mp4` | **final output** |

Debug-only files (only when `--debug_dilation True` or `--debug_fusion True`):

| File | Content |
|---|---|
| `<stem>_stage2_depthvis_predilate*.mp4` | 4K depth vis BEFORE dilation |
| `<stem>_stage2_4k_warped_predilate*.mp4` | 4K splat using pre-dilation depth |
| `<stem>_stage2_4k_mask_predilate*.mp4` | 4K occlusion mask using pre-dilation depth |
| `<stem>_stage2_dilate_debug_grid*.mp4` | 2×3 grid: pre/post dilation × {depth_vis, mask, warped} |
| `<stem>_stage5_soft_weight_pre*.mp4` | Fusion weight WITHOUT post-blur dilation (grayscale) |
| `<stem>_stage5_soft_weight_post*.mp4` | Fusion weight WITH post-blur dilation (the one actually used) |
| `<stem>_stage5_fused_pre*.mp4` | Fused output using pre-soft-dilation weight |
| `<stem>_stage5_fusion_debug_grid*.mp4` | 2×2 grid: pre/post soft-mask-dilation × {weight, fused} |

### Depth-to-disparity mapping

Stage 1-2 turns normalized inverse-depth `d` into per-pixel horizontal disparity using:

```
disp = (d − zero_depth) × scale_factor × max_disp
```

with defaults `zero_depth=0.0`, `scale_factor=1.0`, giving `disp = d × max_disp` (range `[0, max_disp]`, pure pop-out from the screen plane).

Common adjustments:

```bash
bash run_hires_fusion.sh video.mp4 --max_disp 30                            # stronger 3D
bash run_hires_fusion.sh video.mp4 --zero_depth -0.1                        # more pop-out anchoring
bash run_hires_fusion.sh video.mp4 --zero_depth 0.2                         # add push-back to background
bash run_hires_fusion.sh video.mp4 --zero_depth 0.5 --scale_factor 2.0      # legacy symmetric mapping
```

For the full picture — formula derivation, what `d` actually is, the sign-convention difference between this code and academic stereo literature, the default-change history, and tuning recipes for pop-out vs. push-back — see [`docs/STEREO_DEPTH_CONTROL.md`](docs/STEREO_DEPTH_CONTROL.md).

### The 4 dilation knobs

There are 4 places where dilation can happen, each with a different role. Knowing which one to tune for which artifact is critical:

| Knob | Where | Default | Operates on | What it does |
|---|---|---|---|---|
| `--depth_dilate_size N` | Stage 1-2, after 4K bicubic upsample | `0` (off) | float32 depth (4K) | Sharpens object silhouettes that bicubic upsampling softened. Promotes ramp pixels to full foreground depth so the silhouette warps cleanly. Use when you see "smeared" boundary pixels in the warped output. |
| `--mask_dilate_size N` | Stage 4-6, **pre-blur** | `5` | uint8 binary mask | Expands the hole **before** Gaussian blur, so thin holes (a few pixels wide) survive blurring with their plateau intact. Without this, narrow disocclusion holes get a soft-weight max around 0.3 instead of 1.0, leaving residual splat color in the hole. |
| `--blur_ksize N` / `--blur_sigma σ` | Stage 4-6, blur | `21` / `7.0` | float32 mask | Turn binary into continuous soft weight. **`σ` controls the actual ramp width** (~`4σ` pixels). Larger σ = more diffuse blend, smoother seam, but more inpaint bleed into surrounding splat. |
| `--soft_mask_dilate_size N` | Stage 4-6, **post-blur** | `0` (off) | float32 soft mask | Translates the entire blur ramp outward (max-filter on the float weight), expanding the "100% inpaint" plateau by `ceil(N/2)` pixels while preserving the ramp slope. Use when blur alone makes the soft weight peak < 1.0 around small holes, or when you want more inpaint coverage at boundaries without widening the ramp itself. |

The pipeline order inside `feather_mask`:

```
binary  →  dilate(mask_dilate_size)  →  blur(blur_ksize, blur_sigma)  →  dilate(soft_mask_dilate_size)  →  clip
            ^pre-blur, binary uint8     ^introduces continuous values    ^post-blur, float32 max filter
```

Order matters: `dilate(binary) → blur` and `blur → dilate(binary)` produce different results when holes are thin (smaller than the blur kernel). The current ordering preserves thin-hole plateau.

#### Pre-blur dilate vs post-blur dilate — what's the difference? (한국어 설명)

`mask_dilate_size` (Step 1) 와 `soft_mask_dilate_size` (Step 3) 는 둘 다 이름에 "dilate" 가 들어가지만 실제로는 입력 타입이 다르기 때문에 작동 결과가 완전히 다릅니다.

`feather_mask` 의 정확한 흐름은 다음과 같습니다:

```
binary mask
    │ (값: 0 또는 255, uint8)
    ▼
[STEP 1] cv2.dilate(binary, kernel=5×5)         ← --mask_dilate_size
    │ (값: 여전히 0 또는 255, uint8)
    │  → "hole 영역을 미리 살짝 키움"
    ▼
[STEP 2] GaussianBlur(σ=7)
    │ (값: 0.0 ~ 1.0 사이 연속값, float32)         ← ★ 여기서 처음으로 soft (연속) 값 등장
    │  → "경계에 ramp 생성, sharp step → soft transition"
    ▼
[STEP 3] cv2.dilate(float mask, kernel=N×N)     ← --soft_mask_dilate_size
    │ (값: 0.0 ~ 1.0, float32, ramp 모양은 그대로)
    │  → "이미 soft한 ramp 전체를 바깥쪽으로 한 번 더 밀어냄"
    ▼
soft fusion weight (최종 결과)
```

즉 **Step 3 의 출력 결과를 곧 "soft fusion weight" 라고 부릅니다.** 별개의 두 단계가 아니라 **한 단계의 결과에 이름을 붙인 것**입니다.

##### 두 dilate 의 차이

|  | **Step 1**: pre-blur dilate | **Step 3**: post-blur dilate |
|---|---|---|
| 옵션명 | `--mask_dilate_size` | `--soft_mask_dilate_size` |
| Default | `5` (항상 켜짐) | `0` (default 꺼짐) |
| 입력 | uint8 binary (값: 0 / 255) | float32 soft (값: [0, 1] 연속) |
| `cv2.dilate` 의 동작 | 0 과 255 만 있는 영역에서 max → **여전히 0 / 255** | 연속값에서 max → **연속값 그대로 유지** |
| 효과 | hole (1 영역) 을 sharp 하게 확장. 모양만 키움 | 이미 만들어진 ramp 전체를 바깥쪽으로 평행 이동 |
| Ramp 폭 | (영향 없음, blur 가 결정) | **그대로 유지** (slope 보존) |
| Plateau (값 = 1.0 인 영역) | blur 후에도 plateau 가 살아남도록 미리 키움 | plateau 를 추가로 외곽으로 확장 |

비유하자면:
- Step 1 = "빵 반죽을 굽기 전에 미리 크게 만든다"
- Step 3 = "이미 구운 빵을 통째로 옆자리로 옮긴다"

둘 다 "크게 만든다" 라고 부를 수 있지만 실제 동작은 완전히 다릅니다.

##### 그림으로

값이 가로축 위치에 따라 어떻게 변하는지 한 줄로 보면:

```
binary mask:
    배경 0 0 0 0 0 0 [hole] 0 0 0 0 0 0 0 0
                    ┌──┐
                    │  │
    ────────────────┘  └─────────────────  (sharp step)


Step 1 후 (mask_dilate_size=5):
                  ┌──────┐
                  │      │
    ──────────────┘      └──────────────  (옆으로 더 넓어짐, 여전히 sharp)


Step 2 후 (blur σ=7):
                ╱─────╲
              ╱         ╲
    ────────╱             ╲────────────  (양쪽에 ramp 생김, plateau 약간 좁아짐)


Step 3 후 (soft_mask_dilate_size=11):
              ╱─────────╲
            ╱             ╲
    ──────╱                 ╲──────────  (ramp slope 동일, plateau 가 더 넓어짐)
```

Step 3 는 ramp 의 모양 (기울기, 부드러움) 은 그대로 두고 **"100% inpaint" 영역을 바깥쪽으로 더 확장**하는 역할입니다.

##### 언제 Step 3 가 필요한가

기본은 `--soft_mask_dilate_size 0` (꺼짐) 입니다. 다음과 같은 경우에 켭니다:

1. **얇은 hole 에서 plateau 가 안 살아남을 때**: blur 가 너무 강하면 작은 hole 에서 weight 가 0.7 정도까지밖에 안 올라가 splat 색이 30% 섞여 들어옴. Step 1 만으로 부족하면 Step 3 로 한 번 더 보강.
2. **경계에서 splat detail 을 일부러 버리고 싶을 때**: 4K splat 이 sharp 하지만 1920 에서 올라온 inpaint 와 만나는 boundary 에 misalignment 가 있을 때, Step 3 를 키우면 boundary 근처 픽셀이 더 inpaint 색을 따라가서 misalignment artifact 가 가려짐.
3. **Step 1 과의 차이**: Step 1 은 binary 단계에서 키우므로 ramp 자체가 더 가파르게 만들어집니다 (plateau 가 넓어진 만큼 ramp 가 끝쪽으로 밀림). Step 3 는 ramp slope 를 보존하면서 plateau 만 늘립니다. **부드러운 transition 을 유지하면서 inpaint 영역만 확장**하고 싶으면 Step 3 가 적합.

### Options

#### Stage 1-2

| Flag | Default | Meaning |
|------|---------|---------|
| `--depth_res N` | `1920` | DepthCrafter long-side. `1280` / `1024` for more memory headroom. |
| `--max_disp N` | `20.0` | Horizontal disparity scale (in 4K pixels). With default `zero_depth=0, scale_factor=1`, output disparity range is `[0, max_disp]`. |
| `--zero_depth F` | `0.0` | Depth value mapped to zero disparity (screen plane). `0` = farthest at screen, everything pops out. `0.5` = midpoint (legacy convergence). See [Depth-to-disparity mapping](#depth-to-disparity-mapping). |
| `--scale_factor F` | `1.0` | Multiplicative gain on `(d − zero_depth)`. Default `1.0` keeps `max_disp` as the actual cap on disparity output. Set to `2.0` to reproduce the legacy `(d*2−1)*max_disp` formula together with `--zero_depth 0.5`. |
| `--upscale_method` | `bicubic` | 1920 → 4K upsample. `lanczos` is the main alternative. |
| `--depth_dilate_size N` | `0` | Grayscale max-filter kernel applied to the 4K-upsampled depth. `0` = off. Try `5` / `7` / `11`. Even values are forced to the next odd number. |
| `--debug_dilation BOOL` | `False` | When `True` AND `depth_dilate_size > 0`, save pre-dilation versions of depth_vis/warped/mask plus a 2×3 comparison grid mp4. Doubles the Stage 1-2 GPU time. |
| `--process_length N` | `-1` | Limit frame count for quick tests |

#### Stage 3

| Flag | Default | Meaning |
|------|---------|---------|
| `--tile_num N` | `2` | StereoCrafter Stage 2 tile count (`2` is validated end-to-end) |

#### Stage 4-6 (fusion)

| Flag | Default | Meaning |
|------|---------|---------|
| `--mask_dilate_size N` | `5` | Pre-blur dilation of the binary mask (uint8). `0` disables. Suffix encodes `pd{N}` for non-default values (including `pd0`). |
| `--blur_ksize N` | `21` | Gaussian blur kernel size. Must be odd; even values are forced odd. `0` disables blur entirely. |
| `--blur_sigma σ` | `7.0` | Gaussian blur σ. Effective ramp width ≈ `4σ` pixels. Suffix encodes `bs{σ}` for non-default values. |
| `--soft_mask_dilate_size N` | `0` | Post-blur dilation of the float soft mask. `0` = off. Try `11` / `21` / `41` at 4K. Suffix encodes `sd{N}`. |
| `--color_match BOOL` | `True` | Corrects the per-frame color shift introduced by SVD's VAE round-trip in the inpainted right view. Without correction, holes can show a subtle warm cast against the splat background, especially in neutral-color regions. **Default ON** because the symptom shows up on essentially every clip; pass `--color_match False` to disable and reproduce the pre-correction behavior. Specific correction algorithm chosen by `--color_match_method`. See [docs/COLOR_MATCH.md](docs/COLOR_MATCH.md) for full details on why each method exists and when to use it. |
| `--color_match_method M` | `meanstd` | One of `mean` / `meanstd` / `boundary`. Only takes effect when `--color_match True` (the default). **Default `meanstd`** — Reinhard mean+std transfer is a strict superset of plain `mean` at the same cost. Tradeoffs at a glance: <br>• `mean` — global per-channel mean shift. Cheap (~50 ms/frame). Catches uniform bias (letterbox). Suffix `cm`. <br>• `meanstd` (default) — Reinhard transfer: matches mean AND std globally. Catches variance bias in addition to mean. Same cost as `mean`. Suffix `cmms`. <br>• `boundary` — per-hole local mean shift using a ring of splat pixels around each hole. Best when bias varies spatially or when neutral-color holes look red while colored holes look fine. ~200 ms/frame. Suffix `cmb`. <br><br>**Note**: `poisson` was previously available but has been deprecated due to temporal flicker (per-frame fallback branches toggle between adjacent frames as the ForwardWarp mask shifts by 1-2 px). Passing `--color_match_method poisson` now emits a warning and redirects to `meanstd`. Legacy `_cmp.mp4` files in `outputs_hires_fusion/` from earlier runs remain readable by the measurement tool. |
| `--debug_color_match BOOL` | `False` | When `True`, also writes `_stage5_inpaint_right_4k_cm_pre*.mp4` (the raw SVD output upsampled to 4K, shared across method sweeps) and `_stage5_inpaint_right_4k_cm_post*.mp4` (the post-correction version, varies with method). These intermediate files let `tools/measure_color_match.py --mode raw` measure SVD bias directly (non-hole ΔE), which is otherwise erased by fusion. Off by default to save disk space. |
| `--boundary_dither BOOL` | `False` | Master switch for output dithering. Adds noise to the **fused RGB output only** (never to the fusion soft mask), to mask chroma quantization banding at region boundaries. Where the RGB noise is applied depends on `--dither_region`. Off by default; turn on when residual boundary visibility remains after tuning `--mask_dilate_size` / `--blur_ksize` / `--soft_mask_dilate_size`. Suffix: see below. |
| `--dither_amount N` | `2` | Strength for `--boundary_dither`. `0` disables. `1`-`2` gentle, `3`-`5` stronger. Higher = more visible noise but more effective against banding. |
| `--dither_pattern P` | `uniform` | `uniform` (per-pixel iid random noise) or `bayer` (4x4 ordered dithering with per-frame phase shift). Bayer is more effective at breaking chroma banding in static / slow content where uniform random can flicker; uniform is preferable for fast motion. Same per-pixel cost. Suffix changes from `dth{N}` to `dthb{N}`. Note: the Bayer field follows the reference shader's `(bayer - 0.5) * amount` scaling, so at a given `--dither_amount` its effective peak is roughly half that of `uniform` (which spans the full `±amount`). To match strengths, use a `bayer` amount about 2x the `uniform` amount. |
| `--dither_region R` | `transition` | Where the post-fusion RGB noise is applied: `transition` (soft-weight ramp only, default), `hole` (ramp + plateau — also targets banding in flat inpaint interiors, splat region untouched), `global` (full frame — touches original splat content; use sparingly). Suffix gains `h` or `g` modifier. |
| `--dither_edge_aware BOOL` | `False` | When `True`, computes a Sobel edge map on the splat and suppresses dithering at strong edges via smoothstep around `--dither_edge_threshold`. Useful when `--dither_region` is `hole` or `global` and visible noise on sharp inpaint detail (eyes, teeth, fine textures) is a concern. ~30ms extra per 4K frame. Suffix gains `e` modifier. |
| `--dither_edge_threshold F` | `0.1` | Luminance gradient magnitude (in `[0, 1]`) at which `--dither_edge_aware` fully suppresses dithering. Lower values suppress on weaker edges (more conservative); higher values let dithering through except at the strongest edges. Tune by eye on representative content. |
| `--dump_dither_debug BOOL` | `False` | When `True`, dumps **nine intermediate PNGs** showing every step of the dither pipeline for one frame: `soft_raw`, `transition`, `zone_raw`, `edge_magnitude`, `edge_weight`, `zone_final`, `rgb_noise`, `fused_before_noise`, `fused_final`. Dithering is applied **only to the fused RGB output**, never to the fusion soft mask (`soft_raw` is shown for reference but not perturbed). Steps 04/05 (`edge_*`) are written only when `--dither_edge_aware True`; steps 03/06/07/08 only when `--boundary_dither True`. PNGs land in `--save_dir` with prefix `<stem>_dither_debug{suffix}_f{N}_NN_*.png` where `{N}` is `--dither_debug_frame` and `{NN}` is the step number. Designed for inspecting a single visible artifact, not per-frame video dumps. |
| `--dither_debug_frame N` | `0` | Which frame's pipeline to dump when `--dump_dither_debug True`. Out-of-range values clamp to `[0, num_frames-1]`. Only this single frame's intermediate fields are dumped — the rest of the video processes normally with zero debug overhead. |
| `--debug_fusion BOOL` | `False` | When `True` AND `soft_mask_dilate_size > 0`, save fusion weight (pre/post) and fused (pre/post) plus a 2×2 comparison grid mp4. Pure CPU, ~30 s overhead per 100 frames. |

#### Pipeline-wide

| Flag | Default | Meaning |
|------|---------|---------|
| `--only_stage N` | `0` | Run only one stage (`12` / `3` / `456`). Default `0` = all. Useful for sweeping fusion params after Stage 1-2/3 are cached. |
| `--save_dir DIR` | `./outputs_hires_fusion` | Output directory |
| `--full_param_names BOOL` | `False` | When `True`, encode every parameter (including those at default) into the output filenames so each file is self-documenting. When `False` (default), only non-default params appear in the suffix. Flipping this changes every filename, so cached intermediates from a previous run will not be reused. |

By default only non-default values are encoded in filenames (`_md30_dr1280_uplan_dd7_pd11_bs14_sd21`) so parameter sweeps don't clobber each other. **Stage 4-6 outputs use a separate (longer) suffix that includes fusion params**, while Stage 1-2 / Stage 3 paths exclude them — this means sweeping `--mask_dilate_size`, `--blur_*`, or `--soft_mask_dilate_size` does not invalidate cached upstream stages.

With `--full_param_names True`, the same defaults-only run produces filenames like:

```
camel_final_sbs_halfwidth_md20_dr1920_upbic_tn2_zd0_sf1_dd0_pd5_bk21_bs7_sd0.mp4
```

Read that as: `max_disp=20, depth_res=1920, upscale=bicubic, tile_num=2, zero_depth=0, scale_factor=1, depth_dilate=0, mask_dilate=5, blur_ksize=21, blur_sigma=7, soft_mask_dilate=0`. Useful for archiving final outputs where you want the parameter set visible without keeping a separate log.

### Suffix codes

Non-default parameter values are encoded into the output filename so sweeps coexist in one directory. A quick reference:

| Code | CLI flag | Encoding |
|---|---|---|
| `md{N}` | `--max_disp` | integer or float |
| `zd{N}` | `--zero_depth` | `round(value × 100)`, e.g. `zd30` = 0.30, `zd-20` = −0.2 |
| `sf{N}` | `--scale_factor` | integer or float |
| `dr{N}` | `--depth_res` | integer |
| `up{3}` | `--upscale_method` | first 3 letters |
| `tn{N}` | `--tile_num` | integer |
| `dd{N}` | `--depth_dilate_size` | integer kernel size |
| `pd{N}` | `--mask_dilate_size` | integer kernel size (pre-blur) |
| `bk{N}` | `--blur_ksize` | integer kernel size |
| `bs{N}` | `--blur_sigma` | integer or float |
| `sd{N}` | `--soft_mask_dilate_size` | integer kernel size (post-blur) |
| `cm` | `--color_match True --color_match_method mean` | presence-only flag (no number) |
| `cmms` | `--color_match True --color_match_method meanstd` | Reinhard mean+std transfer |
| `cmb` | `--color_match True --color_match_method boundary` | per-hole local ring-based correction |
| `cmp` | `--color_match True --color_match_method poisson` | **DEPRECATED** — passing `poisson` redirects to `meanstd` (suffix becomes `cmms`). The `cmp` code is kept for matching pre-existing files. |
| `dth{N}` | `--boundary_dither True --dither_amount N` (uniform, transition) | Default dithering: per-pixel uniform random noise, transition band only. |
| `dthb{N}` | `--dither_pattern bayer` (replaces `dth` with `dthb`) | Bayer 4x4 ordered pattern with per-frame phase shift. |
| `dth{N}h` / `dthb{N}h` | `--dither_region hole` | Region modifier: `h` = hole (transition + plateau). |
| `dth{N}g` / `dthb{N}g` | `--dither_region global` | Region modifier: `g` = global (full frame). |
| `dth{N}e` / `dthb{N}e` | `--dither_edge_aware True` | Modifier: `e` = edge-aware (suppress dither at strong edges). Combines with region: `dthb4he` = bayer + hole + edge-aware, amount 4. |
| `dm{name}` | `--depth_model` / `--dav2_size` / `--depth_path` | depth-source identity, e.g. `dmdav2l`, `dmext_my_file` |

Defaults produce empty bits. For the full encoding rules, worked examples, and how to read a filename back into a parameter set, see [`docs/SUFFIX_ENCODING.md`](docs/SUFFIX_ENCODING.md).

### Debug grids

Two debug grids are available, each gated by its own flag plus a non-zero corresponding kernel size:

```bash
# Stage 1-2 depth-dilation grid (2×3 @ 4K)
bash run_hires_fusion.sh video.mp4 --depth_dilate_size 7 --debug_dilation True
# → <stem>_stage2_dilate_debug_grid_dd7.mp4
#   row 1: PRE-DILATION  | depth_vis | mask | warped
#   row 2: POST-DILATION | depth_vis | mask | warped

# Stage 4-6 fusion-weight grid (2×2 @ 4K)
bash run_hires_fusion.sh video.mp4 --soft_mask_dilate_size 21 --debug_fusion True
# → <stem>_stage5_fusion_debug_grid_sd21.mp4
#   row 1: WEIGHT (PRE soft-mask-dilation)  | FUSED (PRE)
#   row 2: WEIGHT (POST soft-mask-dilation) | FUSED (POST)

# Both at once (Stage 1-2 doubles in GPU time, Stage 4-6 adds ~30 s/100 frames)
bash run_hires_fusion.sh video.mp4 \
    --depth_dilate_size 7 --debug_dilation True \
    --soft_mask_dilate_size 21 --debug_fusion True
```

In the fusion-weight grid, the left column shows the soft fusion weight as grayscale: white (1.0) = "use 100% inpaint here", black (0.0) = "use 100% splat here", gray = blend ramp. The right column is the corresponding fused RGB output. The bottom row uses the actual weight your run will use; the top row is the same weight without the post-blur dilation step, for direct A/B comparison.

### Batch options (`batch_hires_fusion.sh` only)

| Flag | Default | Meaning |
|------|---------|---------|
| `--per_video BOOL` | `true` | `true` = process each video fully (stage 1-2 → 3 → 4-6) before moving to the next. `false` = stage-grouped (all videos through stage 1-2, then all through stage 3, then all through stage 4-6). |
| `--stop_on_error BOOL` | `false` | If `true`, abort the whole batch on the first failure. |

Per-video is the default because you get a finished SBS output for each video as soon as that video completes, which makes long batches easier to monitor and lets you spot-check quality early. Stage-grouped can be useful when you want predictable GPU peak usage across a large batch.

### Why does this help?

- **Detail**: 4K splatted right view keeps the sharpness of the 4K input. Per-pixel forward warp isn't downsample-limited.
- **Hole filling**: StereoCrafter Stage 2 does what it does best — filling occluded regions at its native resolution (1920).
- **Consistency**: A single DepthCrafter pass (at `depth_res`) produces one depth video; splat at 4K and down-sampled version for Stage 2 share the same geometry exactly, so the inpainted and warped regions match at the mask boundary.
- **Output fidelity**: Half-width SBS 3840×2160 matches the 4K container and is widely supported by 3D TVs and VR devices.

### Known caveats

- DepthCrafter has practical memory limits — `depth_res=1920` is already aggressive. If you see OOM, drop to `1280` or `1024`.
- The baseline fusion is alpha feathering; the seam may still be visible in extreme cases (large disparities + high-frequency texture at hole boundary). The 4 dilation knobs above mitigate but do not eliminate this. Frequency-aware fusion is planned as a follow-up.
- Ensure the input's native resolution is actually close to 4K. Feeding a 1080p-upscaled "fake 4K" source just means more compute for no detail gain.

### Further reading

Deeper references that used to be inline in this README have been split out:

- [`docs/STEREO_DEPTH_CONTROL.md`](docs/STEREO_DEPTH_CONTROL.md) — depth-to-disparity formula, what `d` actually is, the sign-convention difference between this code and academic stereo literature, the default-change history (legacy `zd=0.5, sf=2` → current `zd=0, sf=1`), and tuning recipes for pop-out vs. push-back.
- [`docs/SUFFIX_ENCODING.md`](docs/SUFFIX_ENCODING.md) — per-parameter encoding rules, worked examples, the `zero_depth × 100` rule both ways, full mode, implementation notes.
- [`docs/PARAMETER_TUNING.md`](docs/PARAMETER_TUNING.md) — which stages need to rerun when a given parameter changes, sweep workflow (cost-conscious ordering), symptom-driven tuning table.
- [`docs/COLOR_MATCH.md`](docs/COLOR_MATCH.md) — the four `--color_match` methods, their algorithms, when each helps, sweep recipes, and the quantitative measurement tool.
- [`docs/debugging/`](docs/debugging/) — debugging guides for running this pipeline on a remote H100 server via VS Code Remote-SSH: launch configs, attach patterns, CUDA tips, pipeline-specific scenarios.


## 📚 Citation

```bibtex
@article{zhao2024stereocrafter,
  title={Stereocrafter: Diffusion-based generation of long and high-fidelity stereoscopic 3d from monocular videos},
  author={Zhao, Sijie and Hu, Wenbo and Cun, Xiaodong and Zhang, Yong and Li, Xiaoyu and Kong, Zhe and Gao, Xiangjun and Niu, Muyao and Shan, Ying},
  journal={arXiv preprint arXiv:2409.07447},
  year={2024}
}
```
