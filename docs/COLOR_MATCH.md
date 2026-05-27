# Color Match: SVD VAE Bias Correction

This document explains what `--color_match` does, why each of its four methods exists, and how to pick one for your symptom. For the high-level option summary see [`../README.md`](../README.md); for how it fits into the cache invalidation rules see [`PARAMETER_TUNING.md`](PARAMETER_TUNING.md).

## Contents

- [The problem](#the-problem)
- [Pipeline location](#pipeline-location)
- [Method 1: mean (`cm`)](#method-1-mean-cm)
- [Method 2: meanstd (default, `cmms`)](#method-2-meanstd-default-cmms)
- [Method 3: boundary (`cmb`)](#method-3-boundary-cmb)
- [Method 4: poisson (`cmp`) — DEPRECATED](#method-4-poisson-cmp--deprecated)
- [Decision guide](#decision-guide)
- [Sweep recipe](#sweep-recipe)
- [Suffix codes](#suffix-codes)
- [Limitations](#limitations)

## The problem

The inpainted right view in stage 3 is produced by Stable Video Diffusion (SVD), which runs the frames through an autoencoder (`AutoencoderKLTemporalDecoder`) on the way in and out. That encode→decode round-trip shifts per-channel pixel means by a small amount with a fairly characteristic pattern: roughly `R +14, G +10, B -2` for neutral-color content. Two consequences in the fused result:

1. **Letterbox region**: a `(5, 5, 5)` input letterbox in the warped (splat) view becomes `(19, 15, 3)` in the inpaint SBS right view. The fusion step would normally hide this because splat color is used outside holes, but the difference becomes visible at the boundary of any hole that touches the letterbox.

2. **Inside hole regions**: pixels that the SVD fills in carry the bias as well. The bias is the same in absolute terms everywhere but it's only visually obvious where the surrounding content is neutral (gray, white, black, low-saturation skin). Holes adjacent to those regions show a warm cast against the splat background, which makes the seam between hole and non-hole visible. Holes adjacent to colorful regions (red walls, blue sky) hide the bias because their existing chroma signal drowns out the small shift.

Color match corrects this by treating the splat view as ground truth (it never passes through SVD) and adjusting the inpaint view to match.

## Pipeline location

```
Stage 4-6:
  read warped_4k.mp4         (splat, ground truth color)
  read mask.mp4              (occlusion mask, 1 = hole)
  read inpaint_sbs.mp4 → upsample right half to 4K   (SVD output, biased)

  if --color_match True:
      inpaint_right_4k = _apply_color_match(inpaint_right_4k, warped_4k, mask,
                                            method=color_match_method)

  fused = soft_weight * inpaint_right_4k + (1 - soft_weight) * warped_4k
```

Color match runs before fusion, so the corrected inpaint flows naturally through the rest of the pipeline. It does not touch the splat view or the mask.

## Method 1: mean (`cm`)

```
for each frame:
    for each channel c:
        bias[c] = mean(inpaint[non_hole, c]) - mean(splat[non_hole, c])
        inpaint[:, :, c] -= bias[c]
```

Computes the per-channel bias from the non-hole region (where both views agree on ground truth) and subtracts it from the whole inpaint frame.

- **Cost**: ~50 ms per 4K frame
- **Catches**: uniform bias (letterbox returns to its original near-black)
- **Misses**: spatially varying bias (different regions of the frame have different bias magnitudes), variance bias (the spread of values changes through the VAE), boundary discontinuities

This was the first version of color match and is preserved for backward compatibility with files produced before `meanstd` became the default. Suffix `cm`. Use it when you specifically want the absolute simplest correction (e.g., to A/B against `meanstd`).

## Method 2: meanstd (default, `cmms`)

Reinhard color transfer (Reinhard et al. 2001):

```
for each frame, for each channel c:
    inpaint[:, :, c] = (inpaint[:, :, c] - mean_inp) * (std_splat / std_inp) + mean_splat
```

Matches both the per-channel mean and standard deviation against the non-hole region of the splat view.

- **Cost**: ~50 ms per 4K frame (about the same as `mean`)
- **Catches**: mean bias AND variance bias (color "stretches" introduced by the VAE)
- **Misses**: spatially varying bias, boundary continuity

This is the **default method** because it's a strict superset of `mean` at the same cost: matching mean alone is a special case of matching mean+std with the std ratio fixed at 1. In practice the variance shift is usually smaller than the mean shift, so `meanstd` tends to be a marginal improvement over `mean` rather than a dramatic one, but the upside is consistent and the cost is negligible.

## Method 3: boundary (`cmb`)

Per-hole local mean shift:

```
identify each connected component of the mask (each hole)
for each hole:
    dilate the hole by 20px → ring (a band of splat pixels just outside)
    for each channel c:
        bias[c] = mean(inpaint[ring, c]) - mean(splat[ring, c])
        inpaint[hole, c] -= bias[c]
```

Each hole gets its own correction matched to its own immediate surroundings. The 20px ring radius is the default and works well for most 4K content.

- **Cost**: ~200 ms per 4K frame (connected-component pass + per-hole stats)
- **Catches**: spatially varying bias, the "neutral-color holes look red, colored holes don't" symptom
- **Misses**: discontinuity exactly at the hole boundary if the inpaint's gradient differs from splat at that boundary

This is the method that solves the most common real-world symptom. The intuition: a hole inside a gray region sees a gray ring around it; the bias computed from that ring is whatever shift is happening locally in the gray region, regardless of how strong the bias is elsewhere in the frame. Holes inside colorful regions get smaller corrections (because the ring shows smaller measurable bias) and stay matched too.

In a controlled test scene where SVD bias is `R+20` in a gray region and `R+3` in an adjacent red region, `mean` over-corrects the gray hole (residual `R+5` red cast) while `boundary` brings it to exact neutral.

## Method 4: poisson (`cmp`) — DEPRECATED

> **Status (May 2026)**: This method has been deprecated. Passing
> `--color_match_method poisson` now emits a warning and redirects to
> `meanstd`. The implementation remains in the codebase but is no longer
> reachable through the public dispatcher. Legacy `*_cmp.mp4` files in
> output directories can still be inspected via the measurement tool.
>
> **Why deprecated**: cv2.seamlessClone's per-hole behavior is not
> temporally stable. As the ForwardWarp mask shifts by 1-2 px between
> adjacent frames, individual holes alternate between three fallback
> branches (frame-edge, silent-black, cv2.error) and the real
> Poisson-blended branch. The hole colors produced by these paths
> differ noticeably, so the output flickers at the per-frame fallback
> boundary. The marginal ΔE improvement over `meanstd` and `boundary`
> on measured 4K footage (~0.5 vs ~1.2-1.9 ΔE2000) does not justify
> the flicker, and the cost (~3-10 s/frame at 4K) was already a
> deterrent. The section below documents what the method did for
> reference.

Per-hole Poisson seamless cloning via OpenCV:

```
for each hole:
    result = cv2.seamlessClone(
        src=inpaint, dst=splat,
        mask=hole_mask,
        p=distance_transform_argmax(hole_mask),
        flags=cv2.NORMAL_CLONE,
    )
```

Poisson blending (Pérez et al. 2003) solves a partial differential equation that produces an image which matches the splat color exactly at the hole boundary AND preserves the inpaint's internal gradient field. The result is mathematically seamless on a single frame: no visible discontinuity at the boundary, with the inpaint's details still present inside.

The temporal stability issue is not fixable with the per-frame algorithm alone — a robust replacement would need either temporally smoothed mask geometry upstream (e.g. float coverage propagation from stage 1-2 to remove the 1-2 px binary toggling) or per-hole tracking across frames to lock each hole to a single fallback path for its lifetime.

- **Cost** (was): ~3-10 seconds per 4K frame depending on hole count and total hole area.
- **Catches** (was): exact boundary color match on a single frame.
- **Misses**: temporal stability — see above. Also very small holes (over-smoothed), and frame-edge holes (Dirichlet boundary degenerate).

## Decision guide

The default is `--color_match True --color_match_method meanstd` (`cmms` suffix). That handles the common cases well. Start there and only switch methods if you see a specific symptom that calls for something different.

If after running with defaults you're seeing:

- **Letterbox region is back to its original color, but hole-fill regions on neutral-color backgrounds (gray walls, white surfaces, skin) still look reddish**: switch to `boundary`. Global mean+std matches the frame-wide statistics but doesn't compensate for SVD bias that varies between hole-adjacent regions. This is the symptom that motivated `boundary`.
- **A visible discontinuity at the boundary between hole and non-hole**: try wider feather first (`--mask_dilate_size`, `--blur_ksize`, `--soft_mask_dilate_size`) before reaching for a stronger color method. If the discontinuity persists after a wide feather, the cause may be a brightness step (ΔL\* in CIELAB) rather than a chroma step, which the current methods (RGB-channel based) cannot fully eliminate. A future Lab-space boundary correction is the right direction.
- **You want to A/B against the original pre-correction look**: pass `--color_match False`.
- **You want the simplest possible correction (e.g., to verify the default is doing more than mean alone)**: switch to `mean`.
- **All three methods leave residual artifacts**: the issue may not be VAE bias. Check whether the stage 3 grid composition introduced aliasing (try `--upscale_method lanczos` on the inpaint upsample), whether the mask is correctly aligned with the actual disocclusion (check the stage 1-2 debug grid if `--debug_dilation True`), and whether the mask boundary is too sharp for the blend (raise `--blur_sigma`).

## Sweep recipe

Because the active methods (mean / meanstd / boundary) affect only stage 4-6, a method sweep does NOT reinvalidate the upstream cache (stage 1-2 and stage 3 outputs). Each method run takes only the stage 4-6 work, which is CPU-bound and fast.

```bash
# Run all three methods + the baseline (no color_match)
for METHOD in mean meanstd boundary lab_meanstd lab_boundary; do
    bash run_hires_fusion.sh video.mp4 \
        --only_stage 456 \
        --color_match True \
        --color_match_method $METHOD
done

# Also keep the no-correction baseline for direct comparison
bash run_hires_fusion.sh video.mp4 --only_stage 456 --color_match False
```

Output files:

```
<stem>_final_sbs_halfwidth.mp4              # no color match (baseline)
<stem>_final_sbs_halfwidth_cm.mp4           # method=mean
<stem>_final_sbs_halfwidth_cmms.mp4         # method=meanstd
<stem>_final_sbs_halfwidth_cmb.mp4          # method=boundary
<stem>_final_sbs_halfwidth_cmlms.mp4        # method=lab_meanstd
<stem>_final_sbs_halfwidth_cmlb.mp4         # method=lab_boundary
```

Open them in your video player side by side and judge by eye. For the symptoms above the ordering is usually `none < cm ≤ cmms ≤ cmb` in correctness on hole regions, with `cmms` and `cmb` very close on most clips. `cmb` becomes more useful when SVD bias varies spatially within a frame. The Lab variants (`cmlms`, `cmlb`) are designed for cases where residual brightness step (ΔL\*) at the boundary survives the RGB methods.

If residual seam visibility remains even with the strongest color method, layer on boundary dithering:

```bash
# Default: uniform random noise in the transition band
bash run_hires_fusion.sh video.mp4 \
    --only_stage 456 \
    --color_match_method boundary \
    --boundary_dither True --dither_amount 2
# Output: <stem>_final_sbs_halfwidth_cmb_dth2.mp4

# For slow / static content where uniform random can flicker:
bash run_hires_fusion.sh video.mp4 \
    --only_stage 456 \
    --color_match_method boundary \
    --boundary_dither True --dither_amount 2 \
    --dither_pattern bayer
# Output: <stem>_final_sbs_halfwidth_cmb_dthb2.mp4

# When the banding is in the hole interior (plateau), not just the boundary:
bash run_hires_fusion.sh video.mp4 \
    --only_stage 456 \
    --color_match_method boundary \
    --boundary_dither True --dither_amount 2 \
    --dither_pattern bayer --dither_region hole
# Output: <stem>_final_sbs_halfwidth_cmb_dthb2h.mp4

# Plus edge preservation when sharp detail is visible inside the hole:
bash run_hires_fusion.sh video.mp4 \
    --only_stage 456 \
    --color_match_method boundary \
    --boundary_dither True --dither_amount 2 \
    --dither_pattern bayer --dither_region hole --dither_edge_aware True
# Output: <stem>_final_sbs_halfwidth_cmb_dthb2he.mp4
```

Dithering combines two effects: (A) spatial noise on the soft mask in the transition band (breaks the iso-line contour, independent of `--dither_region`), and (B) noise on the fused RGB output (masks chroma quantization banding, applied to the region chosen by `--dither_region`). See [`PARAMETER_TUNING.md`](PARAMETER_TUNING.md) for symptom-to-recipe mapping. Pattern choice: `uniform` for fast motion (codec-friendly), `bayer` for slow/static content (more effective at breaking banding without temporal flicker). The edge-aware modifier helps when `--dither_region hole` or `global` is producing visible noise on sharp inpaint detail.

## Quantitative measurement

For a per-method numeric comparison rather than eye judgement, use `tools/measure_color_match.py`. It supports two measurement modes that evaluate different stages of the pipeline.

### Two modes

**`--mode fused` (default)** — measures the user-visible post-fusion outputs (`_stage5_4k_fused_right*.mp4`). The non-hole region of every fused file equals splat exactly because fusion uses `(1 - soft_weight) * splat` there, so non-hole ΔE is ~0 on every method and uninformative. The tool falls back to evaluating **hole pixels against a per-pixel GT built from the ring-mean splat color** around each hole's connected component. This is what measures seam visibility — the symptom the user sees.

**`--mode raw`** — measures the inpaint_right_4k tensor DIRECTLY, before and after color_match is applied (`_stage5_inpaint_right_4k_cm_pre*.mp4` and `_stage5_inpaint_right_4k_cm_post*.mp4`). These files are only written when the pipeline is run with `--debug_color_match True`. In raw mode the non-hole region carries the full SVD/VAE bias (it hasn't been overwritten by fusion yet), so `--eval-region non_hole` becomes the meaningful evaluation: how much bias is left after each correction method, measured against splat as ground truth.

Use both. `--mode raw --eval-region non_hole` answers "how much SVD bias did color_match remove?". `--mode fused` (default eval-region hole) answers "how visible is the residual seam after fusion?". The two answers are correlated but not identical -- a method can leave non-hole bias but still produce a clean seam if its boundary handling is good.

### Generating the inputs

For fused mode (default), the standard pipeline output already has what's needed:

```bash
for METHOD in mean meanstd boundary lab_meanstd lab_boundary; do
    bash run_hires_fusion.sh video.mp4 \
        --only_stage 456 \
        --color_match True \
        --color_match_method $METHOD
done
bash run_hires_fusion.sh video.mp4 --only_stage 456 --color_match False  # baseline
```

For raw mode, add `--debug_color_match True` to also dump the inpaint_right_4k snapshots:

```bash
for METHOD in mean meanstd boundary lab_meanstd lab_boundary; do
    bash run_hires_fusion.sh video.mp4 \
        --only_stage 456 \
        --color_match True \
        --color_match_method $METHOD \
        --debug_color_match True
done
```

The `cm_pre.mp4` file is shared across all methods (it's the raw SVD output, identical for any color_match_method), so only one cm_pre file ends up on disk regardless of how many methods you sweep. The `cm_post.mp4` files vary with method.

### Running the tool

```bash
# Fused mode (default): measure seam visibility on final outputs
python tools/measure_color_match.py \
    --stem CAMEL01 \
    --outputs-dir outputs_hires_fusion \
    --save-dir measurements/CAMEL01_fused \
    --n-frames 8

# Raw mode: measure SVD bias remaining after correction
python tools/measure_color_match.py \
    --stem CAMEL01 \
    --outputs-dir outputs_hires_fusion \
    --save-dir measurements/CAMEL01_raw \
    --n-frames 8 \
    --mode raw \
    --eval-region non_hole
```

### Inputs (discovered by glob; missing files are silently skipped)

For fused mode:
```
<stem>_stage2_4k_warped*.mp4              splat (GT, never passes through SVD)
<stem>_stage2_4k_mask*.mp4                hole mask
<stem>_stage5_4k_fused_right.mp4          baseline (no color_match)
<stem>_stage5_4k_fused_right_cm.mp4       method=mean
<stem>_stage5_4k_fused_right_cmms.mp4     method=meanstd
<stem>_stage5_4k_fused_right_cmb.mp4      method=boundary
<stem>_stage5_4k_fused_right_cmp.mp4      method=poisson (legacy; deprecated)
```

For raw mode (requires --debug_color_match):
```
<stem>_stage2_4k_warped*.mp4
<stem>_stage2_4k_mask*.mp4
<stem>_stage5_inpaint_right_4k_cm_pre*.mp4       baseline (raw SVD output)
<stem>_stage5_inpaint_right_4k_cm_post_cm.mp4    method=mean
<stem>_stage5_inpaint_right_4k_cm_post_cmms.mp4  method=meanstd
<stem>_stage5_inpaint_right_4k_cm_post_cmb.mp4   method=boundary
<stem>_stage5_inpaint_right_4k_cm_post_cmp.mp4   method=poisson (legacy; deprecated)
```

### Outputs

```
measurements/<stem>/
├── summary.json           per-method per-frame metrics
├── summary.md             human-readable comparison table
├── chroma_vs_error.png    ΔE2000 vs splat chroma bin (the chroma-adaptive evidence)
├── lightness_vs_error.png ΔE2000 vs splat lightness bin
├── boundary_consistency.png  per-method boundary ΔE bar chart
├── temporal_stability.png    per-frame ΔE mean trace
├── error_heatmap.png      pixel-wise ΔE2000 map for a representative frame
├── histograms.png         per-channel splat vs each method distribution
└── ratio_chroma.png       (ΔE2000 / RGB-distance) ratio per chroma bin -- evidence that
                           the same RGB bias is more perceptually loud in neutral regions
```

The five axes:

1. **Global distribution** — per-channel Wasserstein and KL divergence between method output and the reference (ring-GT for hole eval, splat for non_hole eval).
2. **Pixel-wise ΔE2000** — mean/median/p95/max in CIEDE2000 (perceptually uniform).
3. **Error by chroma/lightness** — same ΔE2000 binned by the splat's local chroma and L*; reveals where the residual error concentrates. The "neutral-color holes look red" symptom predicts a high value in the leftmost chroma bin (C* < 5) for `baseline` and `mean`/`meanstd`.
4. **Boundary consistency** — for each hole, ΔE between the hole interior color (test) and the ring around it (splat). Lower means the seam is less visible. The strongest practical metric.
5. **Temporal stability** — per-frame mean ΔE2000 trace. Spikes indicate per-frame correction inconsistency (flicker risk).

Bonus `ratio_chroma.png`: ΔE2000 / RGB-Euclidean distance, per chroma bin. If the same RGB bias produces a higher perceptual ΔE at low chroma than at high chroma, this curve is decreasing — direct evidence that a chroma-adaptive correction is justified.

### Expected ordering

For both modes, the expected ranking when everything works:

```
baseline > cm/mean ≈ cm/meanstd ≥ cm/boundary
```

`boundary` should beat `mean`/`meanstd` specifically in the low-chroma row of `chroma_vs_error.png`. If the actual ordering differs from this — for example if `mean` beats `boundary` overall — that's a useful signal that the real SVD bias pattern doesn't match the assumptions behind each method.

The legacy `cm/poisson` slot in the measurement tool is kept so pre-existing `*_cmp.mp4` files from earlier runs still appear in the comparison report when they exist on disk. Production runs no longer produce new `_cmp.mp4` files because `--color_match_method poisson` now redirects to `meanstd`.

## Suffix codes

| Code | Method | Notes |
|------|--------|-------|
| (no `cm` bit) | `--color_match False` | Pre-correction baseline. Pass `--color_match False` to get this. |
| `cm` | `mean` | Backward-compat suffix; matches files produced by version 1 of the feature. |
| `cmms` | `meanstd` | **Default method** when `--color_match True` is given without explicit `--color_match_method`. |
| `cmb` | `boundary` | Per-hole local correction. |
| `cmp` | `poisson` | **DEPRECATED**; passing `poisson` now redirects to `meanstd` (output suffix becomes `cmms`). Reading older `_cmp.mp4` files is still supported by the measurement tool. |

The codes go into the stage 4-6 output suffix only, so changing `color_match_method` does not invalidate cached stage 1-2 / stage 3 files.

## Limitations

- All four methods assume the splat view's non-hole region is faithful ground truth. If the warped output itself has artifacts (severe disocclusion stretch, depth errors), those propagate into the bias estimate.
- `boundary` falls back to a direct copy (no correction) for holes whose ring is smaller than 100 pixels. Tiny holes inherit whatever residual bias they had.
- All methods are per-frame and do not enforce temporal consistency across frames. In practice the per-frame correction varies smoothly because SVD bias varies smoothly with content, so visible flicker is rare with `mean` / `meanstd` / `boundary`. The previous `poisson` method did exhibit flicker because its per-hole fallback branches toggled between adjacent frames as the ForwardWarp mask shifted by 1-2 px; that's the reason it was deprecated. If you do see flicker with the active methods, the most likely upstream cause is the binary mask threshold in stage 1-2 (`occ > 0.5`) producing different hole shapes between frames; investigating a float-coverage propagation path through stage 1-2 to stage 4-6 would address it at the root.
