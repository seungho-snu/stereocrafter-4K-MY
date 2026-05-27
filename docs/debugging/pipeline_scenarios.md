# Pipeline-Specific Debugging Scenarios

Recipes keyed to the actual things that come up while developing stereocrafter-4K. Each scenario links to the code location, breakpoints worth setting, and Watch expressions that reveal what's happening.

## Contents

- [Stage 1-2: ForwardWarp output looks wrong](#stage-1-2-forwardwarp-output-looks-wrong)
- [Stage 1-2: mask seems thicker than the warped holes](#stage-1-2-mask-seems-thicker-than-the-warped-holes)
- [Stage 3: SVD inpainting OOM or hang](#stage-3-svd-inpainting-oom-or-hang)
- [Stage 4-6: investigating a specific color_match method](#stage-4-6-investigating-a-specific-color_match-method)
- [Stage 4-6: residual seam at hole boundary](#stage-4-6-residual-seam-at-hole-boundary)
- [Stage 4-6: dithering effect verification](#stage-4-6-dithering-effect-verification)
- [Measurement tool: where exactly is the metric computed](#measurement-tool-where-exactly-is-the-metric-computed)
- [Measurement tool: a method shows unexpected values](#measurement-tool-a-method-shows-unexpected-values)

## Stage 1-2: ForwardWarp output looks wrong

Symptoms: warped 4K right view has artifacts (smearing, doubled edges, wrong perspective), or mask doesn't align with what should be a disocclusion.

Code: `stage12_depth_splat.py`, function `_run_splat_4k` and the `ForwardWarpStereo` class.

Breakpoints to set:

- `stage12_depth_splat.py:142` — after `occ = self.fw(ones, flow)` but before `occ = 1.0 - occ`. Inspect raw coverage.
- `stage12_depth_splat.py:174` — the `occ > 0.5` binarization. The single most impactful line in stage 1-2 — many downstream issues trace here.

Watch expressions while paused:

```python
occ.shape                       # should be (B, 1, H, W) float
occ.min().item()                # 0.0 means full coverage
occ.max().item()                # 1.0 means total disocclusion
(occ > 0.5).float().mean().item()   # current hole ratio with default threshold
(occ > 0.3).float().mean().item()   # what would happen with a thinner mask
(occ > 0.7).float().mean().item()   # thicker
flow.shape                      # (B, 2, H, W); disparity flow
flow.abs().max().item()         # peak disparity; should match --max_disp
```

Quick sanity check (after stage 12 completes): does the output `_stage2_4k_warped.mp4`'s black-pixel ratio (truly disoccluded pixels) match the `_stage2_4k_mask.mp4`'s hole ratio? Run in notebook mode (Method D):

```python
import numpy as np
from decord import VideoReader, cpu
vr_w = VideoReader("outputs_hires_fusion/<stem>_stage2_4k_warped.mp4", ctx=cpu(0))
vr_m = VideoReader("outputs_hires_fusion/<stem>_stage2_4k_mask.mp4", ctx=cpu(0))
w = vr_w.get_batch([0]).asnumpy()[0]
m = vr_m.get_batch([0]).asnumpy()[0, ..., 0]
print(f"warped truly-black ratio: {(w.max(axis=-1) < 10).mean():.3f}")
print(f"mask hole ratio:          {(m > 127).mean():.3f}")
```

These should be close but not identical — the warped image has thin partially-covered regions that show colored pixels but get categorized as "hole" by the `> 0.5` threshold. Big divergence (>3x) means the threshold is wrong for this content.

## Stage 1-2: mask seems thicker than the warped holes

This is a known property of the binary-threshold approach: ForwardWarp produces float coverage values, and the binary threshold at `0.5` includes partially-covered transition pixels in the "hole" region even when they have valid warped color. Documented in [`../COLOR_MATCH.md`](../COLOR_MATCH.md) limitations section.

To visualize:

```python
# Notebook (Method D)
import numpy as np, cv2, matplotlib.pyplot as plt
from decord import VideoReader, cpu

vr_w = VideoReader("outputs_hires_fusion/<stem>_stage2_4k_warped.mp4", ctx=cpu(0))
vr_m = VideoReader("outputs_hires_fusion/<stem>_stage2_4k_mask.mp4", ctx=cpu(0))
w = vr_w.get_batch([42]).asnumpy()[0]
m = vr_m.get_batch([42]).asnumpy()[0, ..., 0]

# Find a hole boundary, take a small crop
ys, xs = np.where(m > 127)
y0, x0 = ys[0], xs[0]  # top-left corner of first hole
crop_w = w[y0-20:y0+50, x0-20:x0+50]
crop_m = m[y0-20:y0+50, x0-20:x0+50]
# Mark the mask boundary on a copy of the warped crop
overlay = crop_w.copy()
overlay[crop_m > 127] = [255, 0, 255]   # magenta on hole region

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(crop_w); axes[0].set_title("warped crop")
axes[1].imshow(crop_m, cmap="gray"); axes[1].set_title("mask")
axes[2].imshow(overlay); axes[2].set_title("warped with mask overlaid")
plt.show()
```

If the magenta region extends past the actually-black part of the warped crop, that's the thickness leak. Mitigation options are in [`../COLOR_MATCH.md`](../COLOR_MATCH.md): adjust `--mask_dilate_size` (won't help — the leak is upstream of dilation), or use a stronger color_match method (e.g. `boundary` or `lab_boundary`) that explicitly handles spatial bias variation.

## Stage 3: SVD inpainting OOM or hang

Stage 3 is the most GPU-heavy step. SVD-XT inpainting with `AutoencoderKLTemporalDecoder` requires substantial VRAM (typically 24+ GB for 4K-ish tiles). Symptoms:

- `CUDA out of memory` after stage 3 starts.
- The process appears to hang for 10+ minutes; `nvidia-smi` shows utilization but no progress.

Recipes:

1. Watch GPU memory live: `watch -n 0.5 nvidia-smi` in a side terminal. If memory climbs to >95% and stalls, the kernel is paging. Lower `--tile_num` (or whichever knob controls tile size) and rerun.

2. Pin to the H100 only with `CUDA_VISIBLE_DEVICES=0`. Stage 3 spread across multiple GPUs is not supported in this repo and accidentally selecting both can cause silent slowdowns.

3. If you suspect the hang is in the model itself, attach with Method B (see [`launch_configs.md`](launch_configs.md)) and check what op is running:

   ```python
   # After attaching:
   import torch
   torch.cuda.current_stream().synchronize()  # force a wait
   ```

   This synchronizes; if you immediately get an error or it actually unblocks, the issue was queue buildup. If it still hangs, the model itself is stuck.

4. Stage 3's StereoCrafter codebase has a custom Tencent license and shouldn't be modified per the fork policy. If the hang is inside `inpainting_inference.py`, the right move is to log around the call site and rerun, not modify the model code.

## Stage 4-6: investigating a specific color_match method

Suppose `cm/lab_boundary` (added recently) is producing unexpected results on a particular clip. The dispatch happens in `stage456_fusion_sbs.py:_apply_color_match`. The Lab boundary code itself is `_color_match_lab_boundary`.

Setup (Method A launch config):

```json
{
    "name": "Stage 4-6 with cm/lab_boundary debug",
    "type": "debugpy",
    "request": "launch",
    "program": "${workspaceFolder}/stage456_fusion_sbs.py",
    "console": "integratedTerminal",
    "cwd": "${workspaceFolder}",
    "args": [
        "--input", "videos/MY_TEST.mp4",
        "--only_stage", "456",
        "--color_match_method", "lab_boundary",
        "--debug_color_match", "True"
    ],
    "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
    "justMyCode": false
}
```

Breakpoints to set:

- `stage456_fusion_sbs.py`, inside `_color_match_lab_boundary`, just after the per-hole `for c in range(3)` block. With `lid` (current hole id) in the locals, you can step through each hole's correction.

Watch expressions:

```python
n_components_total          # how many holes total
n_corrected_total           # how many got a real correction (rest skipped due to small ring)
lid                         # current hole's label
hole_pix.sum()              # current hole's pixel count
ring.sum()                  # current ring's pixel count (should be >= min_ring_pixels)
bias                        # the L*/a*/b* shift applied (one at a time per channel)
i_lab[hole_pix].mean(axis=0)   # current hole's mean Lab before correction
s_lab[ring].mean(axis=0)       # ring's mean Lab (ground truth target)
```

A common surprise: many small holes hit `ring.sum() < min_ring_pixels` and get skipped. The end-of-function log shows the count. If most holes are getting skipped, the issue is upstream (mask geometry) rather than in this method.

## Stage 4-6: residual seam at hole boundary

Symptom: even with wide feather (`--mask_dilate_size 35 --blur_ksize 101 --soft_mask_dilate_size 51`) and the best color_match method, a contour is still visible at hole edges.

Diagnostic steps:

1. Measure the boundary step quantitatively. Pick a frame + row + columns spanning the boundary, then run:

   ```bash
   python tools/measure_color_match.py \
       --stem <stem> --outputs-dir outputs_hires_fusion \
       --save-dir /tmp/boundary_diag \
       --mode fused --eval-region hole \
       --frame-indices "42" --row-range "1080:1100" --col-range "2890:2965"
   ```

   The Lab channel breakdown table in `summary.md` tells you whether the step is luminance (ΔL\*), chroma (Δa\*, Δb\*), or both. Typical real-world case: ΔL\* +1.4, Δb\* +2.0.

2. If it's mostly luminance: `--color_match_method lab_boundary` (added specifically for this case — see [`../COLOR_MATCH.md`](../COLOR_MATCH.md)).

3. If lab_boundary doesn't fully remove it, layer dithering on top:

   ```bash
   bash run_hires_fusion.sh video.mp4 --only_stage 456 \
       --color_match_method lab_boundary \
       --boundary_dither True --dither_amount 2
   ```

4. If the seam still survives, the source is likely upstream (binary-threshold mask leak from stage 1-2) and not in stage 4-6 at all. The "mask seems thicker" scenario above applies.

## Stage 4-6: dithering effect verification

After turning on `--boundary_dither`, verify it's actually doing what's expected (transition band only, not affecting plateau).

Method A launch config with the dither flag on, breakpoint at the end of `fuse_splat_and_inpaint` (in `fusion.py`), inspect `fused` before the return.

In the Debug Console:

```python
> # Sample three regions: outside hole, inside plateau, on boundary
> # (replace with actual coordinates for your frame)

> fused[20, 20]
array([200, 0, 0], dtype=uint8)   # pure splat color, no noise (correct)

> fused[130, 250]
array([0, 0, 200], dtype=uint8)   # pure inpaint color, no noise (correct)

> fused[80, 250]
array([68, 2, 129], dtype=uint8)  # transition; values include +/- noise
```

Or as a single check, compare to a no-dither version run separately (write both as mp4 and diff them):

```python
# Notebook
diff = np.abs(fused_dither.astype(int) - fused_no_dither.astype(int)).mean(axis=-1)
print(f"plateau diff: {diff[20:60, 20:60].mean():.3f}")   # expect ~0
print(f"hole interior diff: {diff[100:160, 200:300].mean():.3f}")  # expect ~0
print(f"boundary band diff: {diff[60:90, 150:350].mean():.3f}")  # expect ~dither_amount
```

If the plateau diff is non-zero, dithering is leaking outside the transition band — a bug worth filing.

## Measurement tool: where exactly is the metric computed

When summary.md shows a surprising number, you may want to see exactly which pixels went into the average. Open `tools/measure_color_match.py` in the editor, add this launch config:

```json
{
    "name": "measure_color_match (specific row/col)",
    "type": "debugpy",
    "request": "launch",
    "program": "${workspaceFolder}/tools/measure_color_match.py",
    "console": "integratedTerminal",
    "cwd": "${workspaceFolder}",
    "args": [
        "--stem", "CAMEL01",
        "--outputs-dir", "outputs_hires_fusion",
        "--save-dir", "/tmp/measure_debug",
        "--mode", "fused", "--eval-region", "hole",
        "--frame-indices", "42",
        "--row-range", "1080:1100", "--col-range", "2890:2965"
    ],
    "justMyCode": false
}
```

Breakpoint inside `axis2_pixel_error` or `axis2b_lab_channels`. While paused:

```python
> eval_mask.sum()                       # how many pixels feed the metric
> ref_rgb[eval_mask].mean(axis=0)       # reference (ring GT) mean RGB
> test_rgb[eval_mask].mean(axis=0)      # test method's mean RGB
> de_eval.shape, de_eval.mean()         # the ΔE values that get averaged
```

If `eval_mask.sum()` is unexpectedly small, the row/col restriction or hole filter is too tight — see the `_pick_frames` filter and `_build_ring_gt` for why specific pixels might be excluded.

## Measurement tool: a method shows unexpected values

If, say, `cm/boundary` shows much worse numbers than `cm/mean` (the opposite of the expected ordering), the failure mode is usually one of:

1. **Wrong file matched.** Open the summary.md; the "methods found" log line printed at the start of measurement shows which mp4 was assigned to each method. If `cm/boundary` got assigned to a fused file from a different upstream parameter set (because `_find_file` matched the wrong `*` wildcard), the comparison is invalid. Fix by ensuring only one parameter variant exists in the outputs folder for the methods you're sweeping.

2. **Stale mp4 from a previous run.** `--debug_color_match True` writes intermediate files that are skip_existing-aware. If you reran with a code change, those intermediates may not reflect the new code. Delete them explicitly:

   ```bash
   rm outputs_hires_fusion/<stem>_stage5_4k_fused_right_cmb.mp4
   rm outputs_hires_fusion/<stem>_stage5_inpaint_right_4k_cm_post*_cmb.mp4
   # then rerun
   ```

3. **Wrong eval-region for the mode.** `--mode raw --eval-region hole` is rarely what you want; the raw cm_post mp4 has bias everywhere, so non_hole is the meaningful eval. `--mode fused --eval-region non_hole` gives ~0 ΔE on every method (because fusion uses splat there) and isn't useful. The summary.md header shows both the mode and the eval-region; double-check they match the question you're trying to answer.
