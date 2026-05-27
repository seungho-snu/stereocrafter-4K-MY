"""
Color-match quantitative evaluation tool.

Measures how well each fusion variant (baseline + 4 color_match methods)
restores the inpainted right view to match the splat (warped) view, which
is the ground truth for non-hole regions.

Usage:
    python tools/measure_color_match.py \\
        --stem CAMEL01 \\
        --outputs-dir outputs_hires_fusion \\
        --save-dir measurements/CAMEL01 \\
        --n-frames 8

Outputs to <save-dir>/:
    summary.json         per-method metrics
    summary.md           human-readable comparison table
    histograms.png       per-channel 1D distribution overlay
    error_heatmap_*.png  per-method ΔE2000 spatial map
    chroma_vs_error.png  scatter + binned median (the chroma-adaptive evidence)
    lightness_vs_error.png
    boundary_consistency.png
    temporal_stability.png
    ratio_chroma.png     raw-RGB vs ΔE2000 ratio per chroma (patent evidence)

Ground truth:
    splat (4K warped right) is the GT for non-hole pixels because it never
    passes through SVD. Hole regions have no GT; we evaluate them
    indirectly via boundary-ring color consistency with surrounding splat.

The tool reads:
    <stem>_stage2_4k_warped*.mp4              -- the splat (GT)
    <stem>_stage2_4k_mask*.mp4                -- hole mask
    <stem>_stage5_4k_fused_right*.mp4         -- baseline (no color_match)
    <stem>_stage5_4k_fused_right_cm*.mp4      -- method=mean
    <stem>_stage5_4k_fused_right_cmms*.mp4    -- method=meanstd
    <stem>_stage5_4k_fused_right_cmb*.mp4     -- method=boundary
    <stem>_stage5_4k_fused_right_cmp*.mp4     -- method=poisson (legacy/deprecated)

If any method's file is missing it's silently skipped (so partial sweeps
still produce a report on the methods that did finish).
"""

from __future__ import annotations
import os
import glob
import json
import argparse
from pathlib import Path

import numpy as np
import cv2

# Optional deps -- imported lazily so unit tests of pure-numpy bits still work
def _lazy_imports():
    """Return modules that take a few seconds to import."""
    from skimage.color import rgb2lab, deltaE_ciede2000
    from scipy.stats import wasserstein_distance
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return rgb2lab, deltaE_ciede2000, wasserstein_distance, plt


# =============================================================================
# IO
# =============================================================================
def _find_file(outputs_dir, stem, pattern_tail):
    """Glob for stage* file with the given tail, return first match or None."""
    pattern = os.path.join(outputs_dir, f"{stem}{pattern_tail}")
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


def _read_video(path, max_frames=None):
    """Read entire video to (N, H, W, 3) uint8 RGB via decord."""
    from decord import VideoReader, cpu
    vr = VideoReader(path, ctx=cpu(0))
    n = len(vr) if max_frames is None else min(max_frames, len(vr))
    return vr.get_batch(list(range(n))).asnumpy()


def _pick_frames(N, n_pick=8, mask=None, min_hole_ratio=0.02, max_hole_ratio=0.40):
    """
    Pick representative frame indices, evenly spaced, optionally filtered
    by hole-ratio so we don't measure on frames that are all-background or
    all-hole.
    """
    n_pick = min(n_pick, N)
    if mask is None or N <= n_pick:
        return sorted(set(np.linspace(0, N - 1, n_pick).astype(int).tolist()))
    # Try evenly spaced candidates first (3x oversample for filter slack)
    candidates = sorted(set(np.linspace(0, N - 1, min(N, n_pick * 3)).astype(int).tolist()))
    accepted = []
    for idx in candidates:
        if len(accepted) >= n_pick:
            break
        hole_ratio = (mask[idx] > 127).mean()
        if min_hole_ratio < hole_ratio < max_hole_ratio:
            accepted.append(int(idx))
    if len(accepted) < n_pick:
        # Relax filter: take all evenly spaced unique frames
        accepted = sorted(set(np.linspace(0, N - 1, n_pick).astype(int).tolist()))
    return accepted


# =============================================================================
# Color math
# =============================================================================
def _rgb_to_lab(arr_uint8):
    """uint8 RGB (H, W, 3) -> float64 Lab. skimage convention."""
    from skimage.color import rgb2lab
    return rgb2lab(arr_uint8.astype(np.float32) / 255.0)


def _chroma_from_lab(lab):
    """Lab -> chroma (sqrt(a^2 + b^2))."""
    return np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)


def _delta_e_2000(lab_a, lab_b):
    """Per-pixel CIEDE2000 distance."""
    from skimage.color import deltaE_ciede2000
    return deltaE_ciede2000(lab_a, lab_b)


def _build_ring_gt(splat_rgb, mask_binary, ring_radius=20):
    """For each pixel inside a hole, return its 'expected GT color' = mean of
    splat pixels in the ring around that hole's connected component.

    Returns (gt_rgb, hole_mask) where gt_rgb has the same shape as splat_rgb
    but only hole pixels are filled (others are zero), and hole_mask is the
    boolean mask of where gt is valid (non-zero ring area found).
    """
    K = np.ones((ring_radius * 2 + 1, ring_radius * 2 + 1), np.uint8)
    H, W = mask_binary.shape
    gt = np.zeros_like(splat_rgb)
    valid = np.zeros((H, W), dtype=bool)
    n_labels, labels = cv2.connectedComponents((mask_binary > 0).astype(np.uint8))
    for lid in range(1, n_labels):
        hole = labels == lid
        if hole.sum() < 50:
            continue
        dilated = cv2.dilate(hole.astype(np.uint8) * 255, K)
        ring = (dilated > 0) & ~hole
        if ring.sum() < 50:
            continue
        # Each pixel in the hole gets the ring's mean color as its expected GT
        ring_mean = splat_rgb[ring].mean(axis=0).astype(np.uint8)
        gt[hole] = ring_mean
        valid[hole] = True
    return gt, valid


# =============================================================================
# Axis 1: Global color distribution
# =============================================================================
def axis1_distribution(splat_rgb, test_rgb, eval_mask, ref_rgb=None):
    """Per-channel Wasserstein distance between reference and test, over eval_mask.

    `eval_mask` (bool, HxW) selects which pixels to compare.
    `ref_rgb` defaults to splat_rgb (so non-hole comparison uses splat directly).
    For hole comparison, ref_rgb should be the ring-mean GT.

    Returns dict with per-channel Wasserstein and KL divergences.
    """
    from scipy.stats import wasserstein_distance
    if ref_rgb is None:
        ref_rgb = splat_rgb
    res = {}
    for c, name in enumerate(["R", "G", "B"]):
        s_pix = ref_rgb[..., c][eval_mask].ravel()
        t_pix = test_rgb[..., c][eval_mask].ravel()
        if len(s_pix) < 50:
            res[f"wasserstein_{name}"] = 0.0
            res[f"kl_{name}"] = 0.0
            continue
        # Subsample to speed up - Wasserstein is O(n log n)
        if len(s_pix) > 50000:
            sub = np.random.RandomState(0).choice(len(s_pix), 50000, replace=False)
            s_pix, t_pix = s_pix[sub], t_pix[sub]
        w = float(wasserstein_distance(s_pix, t_pix))

        eps = 1e-8
        s_hist, _ = np.histogram(s_pix, bins=64, range=(0, 256), density=True)
        t_hist, _ = np.histogram(t_pix, bins=64, range=(0, 256), density=True)
        s_hist = s_hist + eps
        t_hist = t_hist + eps
        kl = float(np.sum(t_hist * np.log(t_hist / s_hist)))

        res[f"wasserstein_{name}"] = w
        res[f"kl_{name}"] = kl
    return res


# =============================================================================
# Axis 2: Pixel-wise error (ΔE2000)
# =============================================================================
def axis2_pixel_error(splat_rgb, test_rgb, eval_mask, ref_rgb=None):
    """ΔE2000 statistics on pixels selected by eval_mask, comparing against ref_rgb.

    For non-hole evaluation, ref_rgb = splat (the GT).
    For hole evaluation, ref_rgb should be the ring-mean GT.

    Returns mean, median, p95, p99, max, and the full ΔE map (over eval_mask).
    """
    if ref_rgb is None:
        ref_rgb = splat_rgb
    ref_lab = _rgb_to_lab(ref_rgb)
    test_lab = _rgb_to_lab(test_rgb)
    de = _delta_e_2000(ref_lab, test_lab)
    de_eval = de[eval_mask]

    if len(de_eval) == 0:
        stats = {f"deltaE_{k}": 0.0 for k in ("mean", "median", "p95", "p99", "max")}
    else:
        stats = {
            "deltaE_mean": float(de_eval.mean()),
            "deltaE_median": float(np.median(de_eval)),
            "deltaE_p95": float(np.percentile(de_eval, 95)),
            "deltaE_p99": float(np.percentile(de_eval, 99)),
            "deltaE_max": float(de_eval.max()),
        }
    return stats, de


def axis2b_lab_channels(splat_rgb, test_rgb, eval_mask, ref_rgb=None):
    """Per-channel CIELAB error: separate ΔL*, Δa*, Δb* stats.

    Splits ΔE into perceptually meaningful axes:
      ΔL*  -- lightness step (brightness mismatch at hole boundary)
      Δa*  -- red-green chroma step
      Δb*  -- blue-yellow chroma step
      ΔC*  -- chroma magnitude difference (sqrt(a²+b²) of test vs ref)

    For diagnosing whether residual seam visibility is from lightness
    (which RGB-channel methods don't fully fix) or chroma.

    Returns mean and signed-mean per channel (signed-mean preserves
    direction: positive Δb* = test is more yellow than reference).
    """
    if ref_rgb is None:
        ref_rgb = splat_rgb
    ref_lab = _rgb_to_lab(ref_rgb)
    test_lab = _rgb_to_lab(test_rgb)

    dL = test_lab[..., 0] - ref_lab[..., 0]
    da = test_lab[..., 1] - ref_lab[..., 1]
    db = test_lab[..., 2] - ref_lab[..., 2]
    ref_chroma = np.sqrt(ref_lab[..., 1]**2 + ref_lab[..., 2]**2)
    test_chroma = np.sqrt(test_lab[..., 1]**2 + test_lab[..., 2]**2)
    dC = test_chroma - ref_chroma

    dL_eval = dL[eval_mask]
    da_eval = da[eval_mask]
    db_eval = db[eval_mask]
    dC_eval = dC[eval_mask]

    if len(dL_eval) == 0:
        return {k: 0.0 for k in ("L_signed_mean", "L_abs_mean",
                                  "a_signed_mean", "a_abs_mean",
                                  "b_signed_mean", "b_abs_mean",
                                  "C_signed_mean", "C_abs_mean")}

    return {
        "L_signed_mean": float(dL_eval.mean()),
        "L_abs_mean": float(np.abs(dL_eval).mean()),
        "a_signed_mean": float(da_eval.mean()),
        "a_abs_mean": float(np.abs(da_eval).mean()),
        "b_signed_mean": float(db_eval.mean()),
        "b_abs_mean": float(np.abs(db_eval).mean()),
        "C_signed_mean": float(dC_eval.mean()),
        "C_abs_mean": float(np.abs(dC_eval).mean()),
    }


# =============================================================================
# Axis 3: Error vs chroma / lightness
# =============================================================================
def axis3_by_chroma_lightness(splat_rgb, test_rgb, eval_mask, ref_rgb=None, n_bins=8):
    """Bin per-pixel ΔE by chroma and lightness; return per-bin mean ΔE.

    Bins use the SPLAT's chroma/lightness (the reference for chroma classification).
    ΔE is computed against `ref_rgb` (defaults to splat).
    """
    if ref_rgb is None:
        ref_rgb = splat_rgb
    ref_lab = _rgb_to_lab(ref_rgb)
    test_lab = _rgb_to_lab(test_rgb)
    splat_lab = _rgb_to_lab(splat_rgb)
    de = _delta_e_2000(ref_lab, test_lab)
    chroma = _chroma_from_lab(splat_lab)  # use splat chroma for classification
    lightness = splat_lab[..., 0]

    de_eval = de[eval_mask]
    c_eval = chroma[eval_mask]
    l_eval = lightness[eval_mask]

    # Chroma bins: log-spaced from 0 (neutral) to ~80 (saturated)
    # First bin is 0..5 (true neutral, the symptom region)
    chroma_edges = np.array([0, 5, 10, 20, 30, 45, 60, 80, 200], dtype=np.float32)
    # Lightness bins: 0..100 evenly
    light_edges = np.linspace(0, 100, n_bins + 1)

    chroma_bins = np.digitize(c_eval, chroma_edges) - 1
    light_bins = np.digitize(l_eval, light_edges) - 1
    chroma_bins = np.clip(chroma_bins, 0, len(chroma_edges) - 2)
    light_bins = np.clip(light_bins, 0, len(light_edges) - 2)

    chroma_means = []
    chroma_counts = []
    for i in range(len(chroma_edges) - 1):
        sel = chroma_bins == i
        if sel.sum() > 0:
            chroma_means.append(float(de_eval[sel].mean()))
            chroma_counts.append(int(sel.sum()))
        else:
            chroma_means.append(0.0)
            chroma_counts.append(0)

    light_means = []
    light_counts = []
    for i in range(len(light_edges) - 1):
        sel = light_bins == i
        if sel.sum() > 0:
            light_means.append(float(de_eval[sel].mean()))
            light_counts.append(int(sel.sum()))
        else:
            light_means.append(0.0)
            light_counts.append(0)

    return {
        "chroma_edges": chroma_edges.tolist(),
        "chroma_de_means": chroma_means,
        "chroma_counts": chroma_counts,
        "lightness_edges": light_edges.tolist(),
        "lightness_de_means": light_means,
        "lightness_counts": light_counts,
    }


# =============================================================================
# Axis 4: Boundary consistency (indirect hole evaluation)
# =============================================================================
def axis4_boundary(test_rgb, splat_rgb, mask_binary, ring_radius=20):
    """For each hole, ΔE between hole interior (test) and surrounding ring (splat).

    A perfect correction would make hole interior color exactly match the
    nearby splat color, so this ΔE should be small.
    """
    K = np.ones((ring_radius * 2 + 1, ring_radius * 2 + 1), np.uint8)
    test_lab = _rgb_to_lab(test_rgb)
    splat_lab = _rgb_to_lab(splat_rgb)

    n_labels, labels = cv2.connectedComponents((mask_binary > 0).astype(np.uint8))
    hole_de_list = []
    hole_sizes = []
    for lid in range(1, n_labels):
        hole = labels == lid
        if hole.sum() < 50:
            continue
        dilated = cv2.dilate(hole.astype(np.uint8) * 255, K)
        ring = (dilated > 0) & ~hole
        if ring.sum() < 50:
            continue
        # Mean Lab of hole pixels (test) vs mean Lab of ring pixels (splat)
        hole_mean_lab = test_lab[hole].mean(axis=0)
        ring_mean_lab = splat_lab[ring].mean(axis=0)
        de = _delta_e_2000(hole_mean_lab[None, None], ring_mean_lab[None, None])[0, 0]
        hole_de_list.append(float(de))
        hole_sizes.append(int(hole.sum()))

    if not hole_de_list:
        return {"boundary_de_mean": 0.0, "boundary_de_max": 0.0,
                "n_holes": 0, "hole_de_per_size": []}

    arr = np.array(hole_de_list)
    return {
        "boundary_de_mean": float(arr.mean()),
        "boundary_de_median": float(np.median(arr)),
        "boundary_de_max": float(arr.max()),
        "n_holes": len(arr),
        "hole_de_per_size": list(zip(hole_sizes, hole_de_list)),
    }


# =============================================================================
# Bonus axis: chroma-adaptive visibility ratio
# =============================================================================
def axis_bonus_visibility_ratio(splat_rgb, test_rgb, eval_mask, ref_rgb=None):
    """Per-chroma-bin: ratio of perceptual ΔE2000 to raw RGB Euclidean distance.

    If bias is uniform in RGB space but its perceptual visibility depends on
    chroma, this ratio should DECREASE with chroma (high chroma = bias is
    less visible). This is the patent evidence for chroma-adaptive correction.
    """
    if ref_rgb is None:
        ref_rgb = splat_rgb
    ref_lab = _rgb_to_lab(ref_rgb)
    test_lab = _rgb_to_lab(test_rgb)
    splat_lab = _rgb_to_lab(splat_rgb)
    de = _delta_e_2000(ref_lab, test_lab)
    rgb_dist = np.sqrt(((ref_rgb.astype(np.float32) - test_rgb.astype(np.float32)) ** 2).sum(axis=-1))
    chroma = _chroma_from_lab(splat_lab)

    chroma_edges = np.array([0, 5, 10, 20, 30, 45, 60, 80, 200], dtype=np.float32)
    chroma_bins = np.digitize(chroma[eval_mask], chroma_edges) - 1
    chroma_bins = np.clip(chroma_bins, 0, len(chroma_edges) - 2)

    de_eval = de[eval_mask]
    rgb_eval = rgb_dist[eval_mask]

    ratios = []
    rgb_means = []
    de_means = []
    for i in range(len(chroma_edges) - 1):
        sel = chroma_bins == i
        if sel.sum() == 0:
            ratios.append(0.0)
            rgb_means.append(0.0)
            de_means.append(0.0)
            continue
        r = float((de_eval[sel] / (rgb_eval[sel] + 1e-6)).mean())
        ratios.append(r)
        rgb_means.append(float(rgb_eval[sel].mean()))
        de_means.append(float(de_eval[sel].mean()))

    return {
        "chroma_edges": chroma_edges.tolist(),
        "de_to_rgb_ratio": ratios,
        "rgb_means": rgb_means,
        "de_means": de_means,
    }


# =============================================================================
# Per-method, per-frame evaluation
# =============================================================================
def evaluate_method(splat_video, mask_video, test_video, frame_indices, method_name,
                    eval_region="hole", row_range=None, col_range=None):
    """Run all axes for one method across selected frames.

    eval_region: 'hole' or 'non_hole'.
      - 'non_hole': compares test vs splat directly (only meaningful for
        diagnostics on direct SVD outputs; on fused outputs it's ~0 because
        fusion uses splat in non-hole regions)
      - 'hole' (default): builds a per-pixel GT from the ring-mean splat
        color around each hole's connected component, and compares test vs
        that GT. This is what actually measures color match quality.

    row_range: (r0, r1) tuple or None. If given, restricts eval to those rows.
    col_range: (c0, c1) tuple or None. If given, restricts eval to those cols.

    Returns per-frame results and the aggregated summary.
    """
    per_frame = []
    de_maps = []

    for fi in frame_indices:
        splat = splat_video[fi]
        mask = mask_video[fi]
        test = test_video[fi]
        non_hole = (mask <= 127)
        hole = (mask > 127)

        if eval_region == "non_hole":
            eval_mask = non_hole
            ref_rgb = splat
        else:
            # Build ring-mean GT for each hole's connected component
            ring_gt, ring_valid = _build_ring_gt(splat, mask)
            eval_mask = hole & ring_valid
            ref_rgb = ring_gt

        # Apply optional row/col restriction
        if row_range is not None or col_range is not None:
            roi = np.zeros_like(eval_mask, dtype=bool)
            r0, r1 = row_range if row_range else (0, eval_mask.shape[0])
            c0, c1 = col_range if col_range else (0, eval_mask.shape[1])
            roi[r0:r1, c0:c1] = True
            eval_mask = eval_mask & roi

        valid_count = int(eval_mask.sum())
        if valid_count < 100:
            print(f"  [{method_name} frame {fi}] eval region too small ({valid_count}), skipping")
            continue

        a1 = axis1_distribution(splat, test, eval_mask, ref_rgb=ref_rgb)
        a2_stats, de_map = axis2_pixel_error(splat, test, eval_mask, ref_rgb=ref_rgb)
        a2b = axis2b_lab_channels(splat, test, eval_mask, ref_rgb=ref_rgb)
        a3 = axis3_by_chroma_lightness(splat, test, eval_mask, ref_rgb=ref_rgb)
        # axis4 measures boundary directly (always hole-aware, ignores row/col)
        a4 = axis4_boundary(test, splat, (mask > 127).astype(np.uint8) * 255)
        # bonus visibility ratio measured over eval region
        ab = axis_bonus_visibility_ratio(splat, test, eval_mask, ref_rgb=ref_rgb)

        per_frame.append({
            "frame": int(fi),
            "eval_pixels": valid_count,
            **a1,
            **a2_stats,
            **a2b,
            "chroma_de_means": a3["chroma_de_means"],
            "chroma_counts": a3["chroma_counts"],
            "chroma_edges": a3["chroma_edges"],
            "lightness_de_means": a3["lightness_de_means"],
            "lightness_counts": a3["lightness_counts"],
            "lightness_edges": a3["lightness_edges"],
            "boundary_de_mean": a4["boundary_de_mean"],
            "boundary_de_median": a4.get("boundary_de_median", 0.0),
            "boundary_de_max": a4["boundary_de_max"],
            "n_holes": a4["n_holes"],
            "de_to_rgb_ratio": ab["de_to_rgb_ratio"],
        })
        de_maps.append((fi, de_map))

    # Aggregate across frames
    if not per_frame:
        return {"method": method_name, "frames": [], "aggregate": {}, "de_maps": []}

    keys_scalar = [
        "wasserstein_R", "wasserstein_G", "wasserstein_B",
        "kl_R", "kl_G", "kl_B",
        "deltaE_mean", "deltaE_median", "deltaE_p95", "deltaE_p99", "deltaE_max",
        "boundary_de_mean", "boundary_de_median", "boundary_de_max",
        # Lab channel breakdown
        "L_signed_mean", "L_abs_mean",
        "a_signed_mean", "a_abs_mean",
        "b_signed_mean", "b_abs_mean",
        "C_signed_mean", "C_abs_mean",
    ]
    agg = {k: float(np.mean([f[k] for f in per_frame])) for k in keys_scalar}
    agg["n_frames"] = len(per_frame)
    agg["total_holes"] = int(sum(f["n_holes"] for f in per_frame))
    # bin-wise aggregates (axis 3 + bonus)
    chroma_de_arr = np.array([f["chroma_de_means"] for f in per_frame])
    light_de_arr = np.array([f["lightness_de_means"] for f in per_frame])
    ratio_arr = np.array([f["de_to_rgb_ratio"] for f in per_frame])
    agg["chroma_de_means"] = chroma_de_arr.mean(axis=0).tolist()
    agg["chroma_edges"] = per_frame[0]["chroma_edges"]
    agg["lightness_de_means"] = light_de_arr.mean(axis=0).tolist()
    agg["lightness_edges"] = per_frame[0]["lightness_edges"]
    agg["de_to_rgb_ratio"] = ratio_arr.mean(axis=0).tolist()

    return {
        "method": method_name,
        "frames": per_frame,
        "aggregate": agg,
        "de_maps": de_maps,
    }


# =============================================================================
# Visualization
# =============================================================================
def make_plots(results, save_dir, splat_video, mask_video, frame_indices):
    """Generate all plots for the per-method results."""
    _, _, _, plt = _lazy_imports()

    # Order results by method name (consistent legend order)
    method_order = ["baseline", "cm/mean", "cm/meanstd", "cm/boundary",
                    "cm/lab_meanstd", "cm/lab_boundary", "cm/poisson"]
    results = sorted(results, key=lambda r: method_order.index(r["method"])
                                              if r["method"] in method_order else 99)

    colors = {"baseline": "#888888", "cm/mean": "#1f77b4",
              "cm/meanstd": "#2ca02c", "cm/boundary": "#d62728",
              "cm/lab_meanstd": "#17becf", "cm/lab_boundary": "#e377c2",
              "cm/poisson": "#9467bd"}

    # --- Axis 3a: chroma bins ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for r in results:
        if not r["frames"]:
            continue
        edges = r["aggregate"]["chroma_edges"]
        centers = [(edges[i] + edges[i+1]) / 2 for i in range(len(edges)-1)]
        ax.plot(centers, r["aggregate"]["chroma_de_means"], "-o",
                label=r["method"], color=colors.get(r["method"], "black"))
    ax.set_xlabel("Splat chroma (CIELAB C*)")
    ax.set_ylabel("Mean ΔE2000 vs splat")
    ax.set_title("Color error by chroma bin\n(low chroma = neutral = where the symptom appears)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "chroma_vs_error.png"), dpi=110)
    plt.close(fig)

    # --- Axis 3b: lightness bins ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for r in results:
        if not r["frames"]:
            continue
        edges = r["aggregate"]["lightness_edges"]
        centers = [(edges[i] + edges[i+1]) / 2 for i in range(len(edges)-1)]
        ax.plot(centers, r["aggregate"]["lightness_de_means"], "-o",
                label=r["method"], color=colors.get(r["method"], "black"))
    ax.set_xlabel("Splat lightness (CIELAB L*)")
    ax.set_ylabel("Mean ΔE2000 vs splat")
    ax.set_title("Color error by lightness bin")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "lightness_vs_error.png"), dpi=110)
    plt.close(fig)

    # --- Bonus axis: chroma-adaptive visibility ratio ---
    # Only meaningful for the baseline (unprocessed bias) - shows that
    # perceptual visibility per unit RGB error varies with chroma.
    if any(r["method"] == "baseline" and r["frames"] for r in results):
        baseline_r = [r for r in results if r["method"] == "baseline"][0]
        fig, ax = plt.subplots(figsize=(10, 6))
        edges = baseline_r["aggregate"]["chroma_edges"]
        centers = [(edges[i] + edges[i+1]) / 2 for i in range(len(edges)-1)]
        ax.plot(centers, baseline_r["aggregate"]["de_to_rgb_ratio"], "-o",
                color="#888888", linewidth=2)
        ax.set_xlabel("Splat chroma (CIELAB C*)")
        ax.set_ylabel("ΔE2000 / RGB-distance ratio")
        ax.set_title("Visibility ratio: how perceptually loud is each unit of RGB error?\n"
                     "(Higher = more visible per unit bias. The chroma-adaptive correction hypothesis\n"
                     " is that this curve is non-flat -- patent evidence)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "ratio_chroma.png"), dpi=110)
        plt.close(fig)

    # --- Temporal stability: per-frame ΔE mean ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for r in results:
        if not r["frames"]:
            continue
        xs = [f["frame"] for f in r["frames"]]
        ys = [f["deltaE_mean"] for f in r["frames"]]
        ax.plot(xs, ys, "-o", label=r["method"], color=colors.get(r["method"], "black"))
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Mean ΔE2000 over non-hole region")
    ax.set_title("Per-frame error (temporal stability)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "temporal_stability.png"), dpi=110)
    plt.close(fig)

    # --- Boundary consistency ---
    fig, ax = plt.subplots(figsize=(10, 6))
    method_names = [r["method"] for r in results if r["frames"]]
    boundary_means = [r["aggregate"]["boundary_de_mean"] for r in results if r["frames"]]
    bar_colors = [colors.get(m, "black") for m in method_names]
    ax.bar(method_names, boundary_means, color=bar_colors)
    ax.set_ylabel("Mean ΔE2000 between hole interior and surrounding ring")
    ax.set_title("Boundary consistency (lower = hole color matches its surroundings better)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "boundary_consistency.png"), dpi=110)
    plt.close(fig)

    # --- Histograms (one panel per channel, all methods overlaid) ---
    # Aggregate non-hole pixels from selected frames for a manageable plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fi0 = frame_indices[len(frame_indices) // 2]  # representative frame
    splat = splat_video[fi0]
    mask = mask_video[fi0]
    non_hole = mask <= 127

    bin_edges = np.linspace(0, 256, 65)
    for c, name in enumerate(["R", "G", "B"]):
        s_pix = splat[..., c][non_hole].ravel()
        axes[c].hist(s_pix, bins=bin_edges, color="#888888", alpha=0.4,
                     density=True, label="splat (GT)")
        for r in results:
            if not r["frames"] or r["method"] == "baseline":
                continue
            # Find the test video for this method's representative frame
            # (we don't have it cached; skip detail plot here)
            pass
        axes[c].set_title(f"Channel {name}")
        axes[c].set_xlabel("Pixel value")
        axes[c].set_ylabel("Density")
        axes[c].legend()
    fig.suptitle(f"Color distributions, frame {fi0}, non-hole region only")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "histograms.png"), dpi=110)
    plt.close(fig)

    # --- Per-method ΔE heatmap (one panel per method on one frame) ---
    fi0 = frame_indices[len(frame_indices) // 2]
    n_methods = sum(1 for r in results if r["frames"])
    if n_methods > 0:
        fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 4))
        if n_methods == 1:
            axes = [axes]
        # Find the de_map for fi0 in each result
        i = 0
        vmax_global = 0
        de_for_plot = []
        for r in results:
            if not r["frames"]:
                continue
            de_map = next((dm for f, dm in r["de_maps"] if f == fi0), None)
            if de_map is not None:
                vmax_global = max(vmax_global, float(np.percentile(de_map, 99)))
                de_for_plot.append((r["method"], de_map))
        for (m, dm), ax in zip(de_for_plot, axes):
            im = ax.imshow(dm, cmap="hot", vmin=0, vmax=vmax_global)
            ax.set_title(m)
            ax.axis("off")
        if de_for_plot:
            fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label="ΔE2000")
        fig.suptitle(f"Pixel-wise ΔE2000 heatmap, frame {fi0}\n(brighter = more error vs splat GT)")
        fig.savefig(os.path.join(save_dir, "error_heatmap.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)

    # --- Lab channel breakdown bar chart ---
    # Per-method, signed mean ΔL*, Δa*, Δb*. Positive ΔL* means test is
    # brighter than reference; positive Δb* means test is more yellow; etc.
    # Reveals whether residual error is mostly brightness or mostly chroma.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    method_names = [r["method"] for r in results if r["frames"]]
    Ls = [r["aggregate"]["L_signed_mean"] for r in results if r["frames"]]
    as_ = [r["aggregate"]["a_signed_mean"] for r in results if r["frames"]]
    bs = [r["aggregate"]["b_signed_mean"] for r in results if r["frames"]]
    L_abs = [r["aggregate"]["L_abs_mean"] for r in results if r["frames"]]
    a_abs = [r["aggregate"]["a_abs_mean"] for r in results if r["frames"]]
    b_abs = [r["aggregate"]["b_abs_mean"] for r in results if r["frames"]]

    x = np.arange(len(method_names))
    bar_w = 0.27

    ax = axes[0]
    ax.bar(x - bar_w, Ls, bar_w, label="ΔL* (lightness)", color="#444444")
    ax.bar(x,         as_, bar_w, label="Δa* (red-green)", color="#d62728")
    ax.bar(x + bar_w, bs, bar_w, label="Δb* (blue-yellow)", color="#1f77b4")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=15, ha="right")
    ax.set_ylabel("Signed mean (test - reference)")
    ax.set_title("Lab signed mean per channel\n(direction matters: +ΔL* = test brighter)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    ax.bar(x - bar_w, L_abs, bar_w, label="|ΔL*|", color="#444444")
    ax.bar(x,         a_abs, bar_w, label="|Δa*|", color="#d62728")
    ax.bar(x + bar_w, b_abs, bar_w, label="|Δb*|", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=15, ha="right")
    ax.set_ylabel("Absolute mean")
    ax.set_title("Lab absolute mean per channel\n(magnitude only)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "lab_breakdown.png"), dpi=110)
    plt.close(fig)


def write_summary_md(results, save_dir, args):
    """Human-readable comparison table."""
    md = [
        f"# Color Match Evaluation — `{args.stem}`",
        "",
        f"- Outputs dir: `{args.outputs_dir}`",
        f"- Mode: `{args.mode}` "
        + ("(measuring inpaint_right_4k directly, before and after color_match)"
           if args.mode == "raw" else
           "(measuring post-fusion outputs, the user-visible result)"),
        f"- Frames evaluated: {args.n_frames}",
        f"- Evaluation region: `{args.eval_region}`",
        f"- Ground truth: " + (
            "splat color directly (warped right view, non-hole region)"
            if args.eval_region == "non_hole"
            else "ring-mean splat color around each hole's connected component "
                 "(per-pixel GT inside holes; the only way to evaluate hole "
                 "color quality on fused outputs since fusion already uses "
                 "splat verbatim in non-hole regions)"
        ),
        "",
        "## Aggregate metrics (mean over selected frames)",
        "",
        "| Method | ΔE mean | ΔE median | ΔE p95 | Wasserstein (R/G/B) | Boundary ΔE |",
        "|--------|---------|-----------|--------|----------------------|-------------|",
    ]
    for r in sorted(results, key=lambda r: r["aggregate"].get("deltaE_mean", 999)):
        if not r["frames"]:
            continue
        a = r["aggregate"]
        md.append(
            f"| {r['method']:14} | "
            f"{a['deltaE_mean']:.3f} | "
            f"{a['deltaE_median']:.3f} | "
            f"{a['deltaE_p95']:.3f} | "
            f"{a['wasserstein_R']:.2f} / {a['wasserstein_G']:.2f} / {a['wasserstein_B']:.2f} | "
            f"{a['boundary_de_mean']:.3f} |"
        )
    md.append("")
    md.append("## Lab channel breakdown (signed mean of test - reference)")
    md.append("")
    md.append("| Method | ΔL\\* (lightness) | Δa\\* (red-green) | Δb\\* (blue-yellow) | ΔC\\* (chroma) |")
    md.append("|--------|------------------|------------------|--------------------|----------------|")
    for r in sorted(results, key=lambda r: r["aggregate"].get("deltaE_mean", 999)):
        if not r["frames"]:
            continue
        a = r["aggregate"]
        md.append(
            f"| {r['method']:14} | "
            f"{a.get('L_signed_mean', 0):+.3f} | "
            f"{a.get('a_signed_mean', 0):+.3f} | "
            f"{a.get('b_signed_mean', 0):+.3f} | "
            f"{a.get('C_signed_mean', 0):+.3f} |"
        )
    md.append("")
    md.append("Sign convention: positive means test is shifted in that direction relative to reference. "
              "E.g. ΔL\\* > 0 = test is lighter; Δb\\* > 0 = test is more yellow. The known SVD VAE bias "
              "(R+, G+, B-) produces positive ΔL\\* (lighter) and positive Δb\\* (warmer/yellower). "
              "A correction method's residual ΔL\\* and Δb\\* should be smaller in magnitude than baseline's.")
    md.append("")
    md.append("## Interpretation guide")
    md.append("")
    md.append("- **ΔE mean / median**: perceptual color error (CIEDE2000). 1.0 ≈ just-noticeable difference. <2 excellent, <5 acceptable.")
    md.append("- **Wasserstein**: per-channel distribution distance in pixel-value units. Lower = better global match.")
    md.append("- **Boundary ΔE**: how well each hole's interior color matches the nearby splat ring. Lower = less visible seam.")
    md.append("- **Lower is better in all columns.** Baseline (no color_match) should be the worst row in most.")
    md.append("")
    md.append("## See also")
    md.append("- `chroma_vs_error.png` — error broken down by neutral vs colorful pixels. The chroma-adaptive correction hypothesis predicts a non-flat curve in the baseline.")
    md.append("- `lightness_vs_error.png` — error broken down by light vs dark pixels.")
    md.append("- `boundary_consistency.png` — bar chart of boundary ΔE per method.")
    md.append("- `temporal_stability.png` — per-frame error trace; spikes mean inconsistent correction.")
    md.append("- `error_heatmap.png` — spatial location of error in a representative frame.")
    md.append("- `ratio_chroma.png` — patent evidence: visibility per unit RGB error vs chroma.")
    md.append("- `lab_breakdown.png` — per-method ΔL\\*, Δa\\*, Δb\\* bar chart. Diagnoses whether residual error is lightness or chroma.")

    with open(os.path.join(save_dir, "summary.md"), "w") as f:
        f.write("\n".join(md))


def write_summary_json(results, save_dir):
    """Machine-readable dump (without the heavy de_maps)."""
    clean = []
    for r in results:
        clean.append({
            "method": r["method"],
            "aggregate": r["aggregate"],
            "frames": r["frames"],  # per-frame stats; no de_map
        })
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(clean, f, indent=2)


# =============================================================================
# Main
# =============================================================================
# Two measurement modes — different input files, same axes:
#
#   mode=fused: measure the post-fusion outputs (the user-visible result).
#     The non-hole region of every fused file equals splat exactly because
#     fusion uses `(1 - soft_weight) * splat` there, so non-hole ΔE is ~0
#     across all methods and uninformative. The only meaningful axis is
#     the hole region vs ring-mean splat GT.
#
#   mode=raw: measure inpaint_right_4k DIRECTLY (the SVD output upsampled
#     to 4K), both before and after color_match is applied. These files
#     are only written when --debug_color_match True is passed to the
#     pipeline. Here the non-hole region carries the full SVD/VAE bias,
#     so per-channel mean shift and global Wasserstein become meaningful
#     metrics for "how much bias is left after correction".
#
# The METHODS list below selects which set to load.
METHODS_FUSED = [
    ("baseline",       "_stage5_4k_fused_right.mp4"),
    ("cm/mean",        "_stage5_4k_fused_right*_cm.mp4"),
    ("cm/meanstd",     "_stage5_4k_fused_right*_cmms.mp4"),
    ("cm/boundary",    "_stage5_4k_fused_right*_cmb.mp4"),
    ("cm/lab_meanstd", "_stage5_4k_fused_right*_cmlms.mp4"),
    ("cm/lab_boundary","_stage5_4k_fused_right*_cmlb.mp4"),
    ("cm/poisson",     "_stage5_4k_fused_right*_cmp.mp4"),
]
METHODS_RAW = [
    # raw SVD output (cm_pre) is independent of method; one file shared.
    # We label it 'baseline' since it represents the uncorrected SVD output.
    ("baseline",        "_stage5_inpaint_right_4k_cm_pre*.mp4"),
    ("cm/mean",         "_stage5_inpaint_right_4k_cm_post*_cm.mp4"),
    ("cm/meanstd",      "_stage5_inpaint_right_4k_cm_post*_cmms.mp4"),
    ("cm/boundary",     "_stage5_inpaint_right_4k_cm_post*_cmb.mp4"),
    ("cm/lab_meanstd",  "_stage5_inpaint_right_4k_cm_post*_cmlms.mp4"),
    ("cm/lab_boundary", "_stage5_inpaint_right_4k_cm_post*_cmlb.mp4"),
    ("cm/poisson",      "_stage5_inpaint_right_4k_cm_post*_cmp.mp4"),
]
# Back-compat alias (other places in this file still reference METHODS)
METHODS = METHODS_FUSED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True,
                    help="Video stem name (e.g. 'CAMEL01' for CAMEL01_*.mp4)")
    ap.add_argument("--outputs-dir", default="outputs_hires_fusion",
                    help="Directory containing the pipeline outputs")
    ap.add_argument("--save-dir", required=True,
                    help="Where to write measurements (will be created)")
    ap.add_argument("--n-frames", type=int, default=8,
                    help="Number of representative frames to evaluate (default 8)")
    ap.add_argument("--max-frames", type=int, default=200,
                    help="Cap on total frames loaded into memory")
    ap.add_argument("--mode", choices=["fused", "raw"], default="fused",
                    help="Which set of inputs to evaluate. 'fused' (default) "
                         "measures the post-fusion outputs (_stage5_4k_fused_right*). "
                         "'raw' measures inpaint_right_4k directly before and after "
                         "color_match -- requires the pipeline to have been run with "
                         "--debug_color_match True. In raw mode, --eval-region "
                         "non_hole becomes informative (it shows the bias remaining "
                         "after correction).")
    ap.add_argument("--eval-region", choices=["hole", "non_hole"], default="hole",
                    help="Where to compute color error. 'hole' (default) uses "
                         "ring-mean splat color as per-pixel GT inside holes. "
                         "'non_hole' compares test directly to splat in non-hole "
                         "regions (only meaningful for direct SVD outputs; on "
                         "fused outputs this is ~0 by construction).")
    ap.add_argument("--frame-indices", type=str, default=None,
                    help="Comma-separated frame indices to use instead of auto-picking, "
                         "e.g. '0,30,60,90'. Overrides --n-frames. Useful for "
                         "reproducing measurements on a specific frame the user "
                         "has examined by eye.")
    ap.add_argument("--row-range", type=str, default=None,
                    help="Restrict evaluation to row range 'r0:r1' (e.g. '1000:1100'). "
                         "Combined with --col-range, lets the tool measure a specific "
                         "patch around a visible artifact instead of the whole frame.")
    ap.add_argument("--col-range", type=str, default=None,
                    help="Restrict evaluation to col range 'c0:c1' (e.g. '2890:2965'). "
                         "Useful for measuring boundary regions around specific holes.")
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # Find required files
    splat_path = _find_file(args.outputs_dir, args.stem, "_stage2_4k_warped*.mp4")
    mask_path = _find_file(args.outputs_dir, args.stem, "_stage2_4k_mask*.mp4")
    if not splat_path or not mask_path:
        raise FileNotFoundError(
            f"Could not find splat or mask for stem '{args.stem}' in {args.outputs_dir}"
        )
    print(f"[load] splat: {splat_path}")
    print(f"[load] mask:  {mask_path}")

    # Pick the right method set based on mode
    methods_list = METHODS_RAW if args.mode == "raw" else METHODS_FUSED
    print(f"[mode] {args.mode}")

    # Find method files
    method_paths = {}
    for name, tail in methods_list:
        if args.mode == "fused" and name == "baseline":
            # baseline (fused mode) = fused_right file without any cm suffix
            candidates = glob.glob(os.path.join(args.outputs_dir,
                                                f"{args.stem}_stage5_4k_fused_right*.mp4"))
            candidates = [c for c in candidates
                          if not any(t in os.path.basename(c) for t in
                                     ["_cm.", "_cm_", "cmms", "cmb", "cmlms", "cmlb", "cmp",
                                      "dth", "dthb"])]
            if candidates:
                method_paths[name] = candidates[0]
        elif args.mode == "raw" and name == "baseline":
            # baseline (raw mode) = cm_pre file (raw SVD output before correction)
            p = _find_file(args.outputs_dir, args.stem, tail)
            if p:
                method_paths[name] = p
        else:
            p = _find_file(args.outputs_dir, args.stem, tail)
            if p:
                method_paths[name] = p
    if not method_paths:
        msg = f"No {args.mode}-mode input files found for stem '{args.stem}' in {args.outputs_dir}"
        if args.mode == "raw":
            msg += "\nHint: re-run the pipeline with --debug_color_match True to generate them."
        raise FileNotFoundError(msg)
    print(f"[load] methods found: {list(method_paths.keys())}")
    for name, p in method_paths.items():
        print(f"  {name:14} : {p}")

    # Load videos
    splat_video = _read_video(splat_path, args.max_frames)
    mask_4ch = _read_video(mask_path, args.max_frames)
    mask_video = mask_4ch[..., 0]  # mp4 was 3ch broadcast; collapse to (N, H, W)
    print(f"[load] splat shape: {splat_video.shape}, mask shape: {mask_video.shape}")

    # Parse range options
    def _parse_range(s, max_val):
        if s is None:
            return None
        a, b = s.split(":")
        return (max(0, int(a)), min(max_val, int(b)))

    H_full, W_full = splat_video.shape[1], splat_video.shape[2]
    row_range = _parse_range(args.row_range, H_full)
    col_range = _parse_range(args.col_range, W_full)

    # Frame selection: manual override or auto-pick
    if args.frame_indices is not None:
        try:
            frame_indices = [int(x.strip()) for x in args.frame_indices.split(",")]
            frame_indices = [i for i in frame_indices if 0 <= i < splat_video.shape[0]]
        except ValueError:
            raise ValueError(f"--frame-indices must be comma-separated ints; got {args.frame_indices!r}")
        print(f"[pick] frames (manual): {frame_indices}")
    else:
        frame_indices = _pick_frames(splat_video.shape[0], n_pick=args.n_frames, mask=mask_video)
        print(f"[pick] frames (auto):   {frame_indices}")
    if row_range:
        print(f"[pick] row range:       {row_range[0]}:{row_range[1]}")
    if col_range:
        print(f"[pick] col range:       {col_range[0]}:{col_range[1]}")

    # Evaluate each method
    results = []
    for name in [m[0] for m in methods_list]:
        if name not in method_paths:
            print(f"[skip] {name}: file not found")
            continue
        print(f"\n[eval] {name}")
        test_video = _read_video(method_paths[name], args.max_frames)
        r = evaluate_method(splat_video, mask_video, test_video, frame_indices, name,
                            eval_region=args.eval_region,
                            row_range=row_range, col_range=col_range)
        results.append(r)
        a = r["aggregate"]
        if a:
            print(f"  ΔE mean={a.get('deltaE_mean', 0):.3f}, "
                  f"median={a.get('deltaE_median', 0):.3f}, "
                  f"boundary_de_mean={a.get('boundary_de_mean', 0):.3f}")
        del test_video

    # Plots & summary
    print(f"\n[viz] writing plots and summary to {args.save_dir}")
    make_plots(results, args.save_dir, splat_video, mask_video, frame_indices)
    write_summary_md(results, args.save_dir, args)
    write_summary_json(results, args.save_dir)
    print(f"[done] see {args.save_dir}/summary.md")


if __name__ == "__main__":
    main()
