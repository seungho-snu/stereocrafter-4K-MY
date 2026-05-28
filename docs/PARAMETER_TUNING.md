# Parameter Tuning Guide

This document is the practical reference for tuning parameters in the hi-res fusion pipeline. It covers two questions:

1. **Which stages need to rerun when I change parameter X?** (Cache invalidation map.)
2. **Which parameter should I tune to fix artifact Y?** (Symptom-driven recipes.)

For the mathematical definition of each parameter, see the main [`../README.md`](../README.md) and [`STEREO_DEPTH_CONTROL.md`](STEREO_DEPTH_CONTROL.md).

## Contents

- [Pipeline recap](#pipeline-recap)
- [Parameter-to-stage dependency map](#parameter-to-stage-dependency-map)
- [Cache invalidation and `skip_existing`](#cache-invalidation-and-skip_existing)
- [Sweep workflow](#sweep-workflow)
- [Symptom-driven tuning](#symptom-driven-tuning)
- [Per-stage parameter checklists](#per-stage-parameter-checklists)

---

## Pipeline recap

The hi-res fusion pipeline has three groups of stages with distinct cost characteristics:

| Stage | What it does | Cost |
|---|---|---|
| Stage 1-2 | Depth inference + 4K depth upsample + forward-warp (splat) | High (DepthCrafter or DAv2 inference, GPU-intensive) |
| Stage 3 | Tiled inpainting at 1920 resolution | Medium (StereoCrafter diffusion, time-intensive) |
| Stage 4-6 | Detail re-injection + alpha feathering + SBS pack | Low (CPU-bound image ops) |

Tuning workflow exploits this asymmetry: re-tune Stage 4-6 parameters frequently (cheap), Stage 3 occasionally (medium), Stage 1-2 sparingly (expensive).

---

## Parameter-to-stage dependency map

When a parameter changes, the affected stages and all downstream stages must rerun. Stages upstream of the change are reusable as cache.

| Parameter | Stage 1-2 | Stage 3 | Stage 4-6 |
|---|:---:|:---:|:---:|
| `--depth_model` | rerun | rerun | rerun |
| `--dav2_size` | rerun | rerun | rerun |
| `--dav2_input_size` | rerun (DAv2 only) | rerun | rerun |
| `--depth_path` | rerun | rerun | rerun |
| `--depth_res` | rerun (DepthCrafter only) | rerun | rerun |
| `--max_disp` | rerun | rerun | rerun |
| `--zero_depth` | rerun | rerun | rerun |
| `--scale_factor` | rerun | rerun | rerun |
| `--depth_dilate_size` | rerun | rerun | rerun |
| `--upscale_method` | rerun (depth upsample) | rerun | rerun |
| `--tile_num` | reuse | rerun | rerun |
| `--mask_dilate_size` | reuse | reuse | rerun |
| `--blur_ksize` | reuse | reuse | rerun |
| `--blur_sigma` | reuse | reuse | rerun |
| `--soft_mask_dilate_size` | reuse | reuse | rerun |
| `--color_match` | reuse | reuse | rerun |
| `--color_match_method` | reuse | reuse | rerun |
| `--boundary_dither` | reuse | reuse | rerun |
| `--dither_amount` | reuse | reuse | rerun |
| `--dither_pattern` | reuse | reuse | rerun |
| `--dither_region` | reuse | reuse | rerun |
| `--dither_edge_aware` | reuse | reuse | rerun |

Practical reading:

- Changing any Stage 1-2 parameter (depth source, depth res, disparity mapping, depth dilation) reruns everything.
- Changing `--tile_num` reruns Stage 3 (inpainting tile geometry) but keeps Stage 1-2 cached.
- Changing any Stage 4-6 fusion knob reruns only Stage 4-6 (cheap).

---

## Cache invalidation and `skip_existing`

By default `skip_existing=True` is set in all stage scripts. When a stage finds its expected output file already on disk, it skips rerun. Combined with suffix encoding, this means:

- Running with the same parameters twice does nothing the second time.
- Running with one parameter changed reruns only the affected stages, **provided** the upstream stage outputs have suffixes that match the new parameter set.

Because non-default parameter values are encoded into filenames (see [`SUFFIX_ENCODING.md`](SUFFIX_ENCODING.md)), parameter changes automatically create new filenames, which forces the appropriate reruns without manually deleting cache files.

### Forcing a rerun

To force a specific stage to rerun while keeping the rest cached, delete the matching output files:

```bash
# Re-tune Stage 4-6 only
rm outputs_hires_fusion/*_stage5_*.mp4 outputs_hires_fusion/*_final_*.mp4
bash run_hires_fusion.sh video.mp4 --mask_dilate_size 7 --blur_sigma 10

# Re-tune Stage 3 (inpainting) only
rm outputs_hires_fusion/*_stage3_*.mp4 outputs_hires_fusion/*_stage5_*.mp4 outputs_hires_fusion/*_final_*.mp4
bash run_hires_fusion.sh video.mp4 --tile_num 3
```

Or use `--only_stage` to run a specific stage range explicitly (e.g., `--only_stage 456`).

---

## Sweep workflow

### Single-parameter sweep

Each sweep value produces a uniquely-named output via suffix encoding, so all results coexist in the same `--save_dir`:

```bash
# zero_depth sweep — Stage 1-2 reruns for each value
for zd in 0.0 -0.1 0.2 0.5; do
  bash run_hires_fusion.sh video.mp4 --zero_depth $zd
done
# → video_final_sbs_halfwidth.mp4         (zd=0, default)
#   video_final_sbs_halfwidth_zd-10.mp4
#   video_final_sbs_halfwidth_zd20.mp4
#   video_final_sbs_halfwidth_zd50.mp4
```

```bash
# blur_sigma sweep — Stage 4-6 reruns for each, Stage 1-2 and 3 reused
for bs in 5 7 10 15; do
  bash run_hires_fusion.sh video.mp4 --blur_sigma $bs
done
# All four runs share the same Stage 1-2 and Stage 3 outputs
```

The second sweep is significantly cheaper because Stage 1-2 (the expensive stage) runs only once.

### Multi-parameter grid

Sweeping over two parameters multiplies the work:

```bash
for md in 20 30; do
  for zd in 0.0 -0.1; do
    bash run_hires_fusion.sh video.mp4 --max_disp $md --zero_depth $zd
  done
done
# 4 runs, all Stage 1-2 because both parameters affect splat geometry
```

### Cost-conscious sweep ordering

When sweeping multiple parameters across different stages, sweep **inside-out** — vary cheap (Stage 4-6) parameters in the inner loop and expensive (Stage 1-2) ones in the outer loop. This maximizes cache reuse:

```bash
for md in 20 30; do                      # Stage 1-2 cost: 2 runs
  for tn in 2 3; do                       # Stage 3 cost: 4 runs
    for bs in 7 10; do                    # Stage 4-6 cost: 8 runs
      bash run_hires_fusion.sh video.mp4 \
          --max_disp $md --tile_num $tn --blur_sigma $bs
    done
  done
done
```

Total: 2 Stage 1-2 runs (most expensive), 4 Stage 3 runs (medium), 8 Stage 4-6 runs (cheap). Reverse ordering would cost 8 Stage 1-2 runs — 4× more expensive.

---

## Symptom-driven tuning

| Symptom | Likely cause | Knob(s) to try |
|---|---|---|
| Pop-out feels weak; scene appears mostly behind screen | Convergence plane too far forward in inverse-depth space | Lower `--zero_depth` (try `0.0`, then `-0.1`) |
| Pop-out too aggressive; viewer fatigue | Either disparity range too large, or too much pop-out anchoring | Lower `--max_disp` first; if still uncomfortable, raise `--zero_depth` slightly |
| 3D effect feels flat overall | Disparity scale too small | Raise `--max_disp` (try 25, then 30) |
| Halo / glow around foreground silhouettes in warped right view | Bicubic upsample softened depth edge → ramp pixels warp inconsistently | Enable `--depth_dilate_size 5` or `7` |
| Residual splat color visible inside small disocclusion holes | Blur too aggressive relative to hole width — soft weight plateau below 1.0 | Raise `--mask_dilate_size` (e.g., 7 or 9), or add `--soft_mask_dilate_size 5` |
| Visible seam between inpainted region and surrounding splat | Blur ramp too narrow | Raise `--blur_sigma` (e.g., 10) and `--blur_ksize` (e.g., 31) |
| Inpaint bleeds into clean splat area too aggressively | Blur ramp too wide | Lower `--blur_sigma` (e.g., 5) and `--blur_ksize` (e.g., 15) |
| Tiling artifacts at 1920 stage | `--tile_num` mismatch with content scale | Try `--tile_num 3` |
| Output looks darker / washed out near object boundaries | Depth dilation incorrectly promoting background pixels to foreground | Lower `--depth_dilate_size`, or set to `0` if not needed |
| Letterbox / black bars show a slight red cast in the output | SVD VAE bias on neutral colors | Default `meanstd` already on; if disabled, pass `--color_match True` (or `--color_match_method mean` for the cheapest correction) |
| Inpainted holes in gray / white / skin regions look reddish vs. surroundings | SVD VAE bias varies spatially; global mean shift underfits | `--color_match True --color_match_method boundary` |
| Visible discontinuity at hole boundary even after `boundary` | Boundary likely has a brightness step (ΔL\* in CIELAB) that the RGB-channel methods don't fully eliminate | Widen the feather (`--mask_dilate_size`, `--blur_ksize`, `--soft_mask_dilate_size`); also try `--upscale_method lanczos` to rule out a stage 3 upsample aliasing source. A Lab-space boundary correction is the right long-term direction. The previous `poisson` method, which used to be suggested here, has been deprecated for temporal flicker reasons (see [`COLOR_MATCH.md`](COLOR_MATCH.md)). |
| Wide feather still leaves a visible iso-line / contour where the soft mask transitions | The ramp itself is too smooth — eye locks onto the iso-line. Also yuv420p chroma quantization can produce visible banding in long ramps. | `--boundary_dither True` (default `--dither_amount 2 --dither_pattern uniform --dither_region transition`). Adds RGB noise to the fused output in the transition band to break the banding. Higher `--dither_amount` (3-5) for stronger effect. For slow / static content, try `--dither_pattern bayer` (structured pattern that's more effective at breaking banding without the temporal flicker uniform random can show on still scenes). |
| Visible banding (color steps) in long gradient regions of the fused output, especially in flat inpaint plateau (not just the boundary) | Stage 5 inpaint has internal chroma quantization from yuv420p encoding of the pre-fusion `_stage5_inpaint_right_4k_cm_post*.mp4`; default `--dither_region transition` only touches the ramp, so the plateau retains the banding | `--dither_region hole` extends the post-fusion RGB noise into the plateau without touching the splat. Combine with `--dither_pattern bayer` if banding is in a slow scene. |
| Dithering at `--dither_region hole` or `global` is visibly noisy on sharp inpaint detail (eyes, teeth, fine textures) | RGB noise is applied uniformly, including over high-detail content where the eye picks it up easily | `--dither_edge_aware True` (Sobel-based edge mask suppresses dithering at edges; flat areas still get full dithering). Tune `--dither_edge_threshold` (default 0.1) if too much / too little suppression. |

For the precise mechanism behind each knob, see the [README Hi-res Fusion section](../README.md#-hi-res-fusion-4k) and especially the "4 dilation knobs" subsection.

---

## Per-stage parameter checklists

### Stage 1-2 (depth + splat)

When tuning here, you are paying full inference cost. Tune once and lock in:

- [ ] `--depth_model` — `depthcrafter` (default, temporally consistent) vs. `dav2` (faster, per-frame) vs. `external` (precomputed)
- [ ] `--max_disp` — overall 3D strength
- [ ] `--zero_depth` — convergence plane (where screen sits)
- [ ] `--scale_factor` — leave at default unless reproducing legacy
- [ ] `--depth_res` — DepthCrafter depth inference resolution, long-side target snapped to 64-multiples (cost vs. detail trade-off). **DepthCrafter only**; ignored when `--depth_model dav2` or `external`. Default `1920`.
- [ ] `--dav2_input_size` — Depth Anything V2 inference resolution, short-side target snapped to 14-multiples. **DAv2 only**; ignored when `--depth_model depthcrafter` or `external`. Default `1078` (= 14 × 77).
- [ ] `--depth_dilate_size` — silhouette sharpening (only if you see halo artifacts)
- [ ] `--upscale_method` — `bicubic` (default) usually fine

### Stage 3 (inpainting)

Medium cost. Tune occasionally:

- [ ] `--tile_num` — tile geometry at 1920 resolution. `2` is standard, `3` for unusual aspect ratios.

### Stage 4-6 (fusion)

Cheap. Tune freely after Stage 1-2 and Stage 3 are locked:

- [ ] `--mask_dilate_size` — pre-blur dilate (default `5`)
- [ ] `--blur_ksize` / `--blur_sigma` — feather ramp (default `21` / `7`)
- [ ] `--soft_mask_dilate_size` — post-blur dilate (default `0`, off)
- [ ] `--color_match` / `--color_match_method` — SVD VAE bias correction (**default ON, method `meanstd`**; methods: `mean` / `meanstd` / `boundary`. `poisson` is deprecated and redirects to `meanstd`.)
- [ ] `--boundary_dither` / `--dither_amount` / `--dither_pattern` / `--dither_region` / `--dither_edge_aware` — transition-band dithering with selectable pattern (uniform/bayer), region (transition/hole/global), and edge preservation (default: off; useful when boundary contour or chroma banding survives the feather)

A typical Stage 4-6 sweep:

```bash
for ms in 5 7 9; do
  for bs in 5 7 10; do
    bash run_hires_fusion.sh video.mp4 --mask_dilate_size $ms --blur_sigma $bs
  done
done
```

9 outputs, all sharing Stage 1-2 and Stage 3 caches.

---

## Related documents

- [`COLOR_MATCH.md`](COLOR_MATCH.md) — `--color_match` methods (`cm` / `cmms` / `cmb` / `cmp`) for SVD VAE bias correction in stage 4-6.
- [`STEREO_DEPTH_CONTROL.md`](STEREO_DEPTH_CONTROL.md) — the disparity-mapping formula and its three parameters.
- [`SUFFIX_ENCODING.md`](SUFFIX_ENCODING.md) — how parameter values become filenames and back.
- [`../README.md`](../README.md) — pipeline overview, "4 dilation knobs" section explains the post-blur dilate vs. pre-blur dilate distinction in depth.
