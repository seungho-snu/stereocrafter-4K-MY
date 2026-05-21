"""
Stage 4-5-6: Upsample inpainted right view to 4K, feather-fuse with warped
right view, compose half-width SBS.

Runs as an INDEPENDENT process. Pure CPU (numpy/cv2). No CUDA needed.

Inputs:
    --input_video, --save_dir, (suffix determinant params)
    --upscale_method {bicubic, lanczos, bilinear}
    --mask_dilate_size, --blur_ksize, --blur_sigma
    --soft_mask_dilate_size (post-blur dilation of float fusion weight)
    --debug_fusion (when True AND soft_mask_dilate_size > 0, saves extra
        files and composes a 2x2 debug grid comparing pre vs post)

Outputs:
    <stem>_stage5_4k_fused_right<suffix_456>.mp4
    <stem>_final_sbs_halfwidth<suffix_456>.mp4

    [with --debug_fusion True]
    <stem>_stage5_soft_weight_pre<suffix_456>.mp4     # fusion weight with sd=0
    <stem>_stage5_soft_weight_post<suffix_456>.mp4    # fusion weight with sd=N
    <stem>_stage5_fused_pre<suffix_456>.mp4           # fused using pre weight
    <stem>_stage5_fusion_debug_grid<suffix_456>.mp4   # 2x2 comparison @ 4K
"""

from __future__ import annotations
import os
import gc
from pathlib import Path

import numpy as np
import cv2
from fire import Fire

from hires_utils import (
    build_param_suffix, build_param_suffix_v2, stage_paths, INTERP_MAP,
    read_video, write_video_ffmpeg, read_meta,
)
from fusion import fuse_video, feather_mask


def _extract_right_from_sbs(sbs: np.ndarray) -> np.ndarray:
    """Take the right half of each SBS frame."""
    _, _, W2, _ = sbs.shape
    return sbs[:, :, W2 // 2:, :].copy()


def _upsample_video(video: np.ndarray, H: int, W: int, method: str) -> np.ndarray:
    interp = INTERP_MAP[method]
    N = video.shape[0]
    out = np.empty((N, H, W, 3), dtype=np.uint8)
    for t in range(N):
        out[t] = cv2.resize(video[t], (W, H), interpolation=interp)
    return out


def _compose_halfwidth_sbs(left_4k: np.ndarray, right_4k: np.ndarray) -> np.ndarray:
    """
    Half-width SBS: each 4K view downsampled horizontally to W/2, concat side by side.
    Output has the same shape as a single 4K frame.

    Uses cv2.INTER_AREA for the 4K -> half-width downsample. This matches the
    interpolation used by stage 3 grid composition (`_compose_grid` in
    stage3_grid_inpaint.py uses INTER_AREA), so the left view that lands in
    this final SBS goes through the same chroma-handling path as the left
    view in the stage 3 inpainting SBS. INTER_CUBIC was used here originally,
    which produces a subtle color-tone difference (cooler / sharper) versus
    INTER_AREA's averaging behavior, especially after libx264 + yuv420p chroma
    subsampling round-trip. The user observed the inpaint SBS left having a
    warm tint and the final SBS left having a cool tint -- mismatched
    interpolation was the cause.

    INTER_AREA is also the correct algorithm for downsampling regardless
    (anti-aliasing); INTER_CUBIC is meant for up- or general resampling and
    can introduce ringing on sharp downsamples.
    """
    assert left_4k.shape == right_4k.shape, (
        f"left {left_4k.shape} vs right {right_4k.shape}"
    )
    N, H, W, _ = left_4k.shape
    W_half = W // 2
    out = np.empty((N, H, W, 3), dtype=np.uint8)
    for t in range(N):
        l_half = cv2.resize(left_4k[t],  (W_half, H), interpolation=cv2.INTER_AREA)
        r_half = cv2.resize(right_4k[t], (W_half, H), interpolation=cv2.INTER_AREA)
        out[t, :, :W_half] = l_half
        out[t, :, W_half:W] = r_half
    return out


# =============================================================================
# Fusion-weight helpers (separate from fuse_video so we can expose the soft
# weight as a video without re-running fusion)
# =============================================================================
def _build_weight_video(
    mask_video_binary: np.ndarray,
    mask_dilate_size: int,
    blur_ksize: int,
    blur_sigma: float,
    soft_mask_dilate_size: int,
) -> np.ndarray:
    """
    Compute the fusion soft-weight video frame-by-frame.

    Parameters
    ----------
    mask_video_binary : (N, H, W) uint8   -- 0 or 255, nonzero = hole

    Returns
    -------
    (N, H, W) float32 in [0, 1]
    """
    N, H, W = mask_video_binary.shape
    out = np.empty((N, H, W), dtype=np.float32)
    for t in range(N):
        out[t] = feather_mask(
            mask_video_binary[t],
            mask_dilate_size=mask_dilate_size,
            blur_ksize=blur_ksize,
            blur_sigma=blur_sigma,
            soft_mask_dilate_size=soft_mask_dilate_size,
        )
    return out


def _weight_to_vis_u8(weight: np.ndarray) -> np.ndarray:
    """(N, H, W) float32 [0,1] -> (N, H, W, 3) uint8 grayscale video."""
    u8 = np.clip(weight * 255.0, 0, 255).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _apply_color_match(
    inpaint_video: np.ndarray,
    splat_video: np.ndarray,
    mask_binary_video: np.ndarray,
    method: str = "mean",
    min_non_hole_ratio: float = 0.05,
) -> np.ndarray:
    """
    Dispatch to a specific color-match method to correct the per-frame color
    shift introduced by SVD's VAE round-trip in the inpainted right view.

    method choices:
      'mean'     - Global per-channel mean shift. Cheap; works well for
                   roughly uniform bias (letterbox).
      'meanstd'  - Reinhard transfer: per-channel mean AND std matched.
                   Catches variance shift on top of mean shift. Still global.
      'boundary' - Per-hole local mean shift. For each connected component
                   of the mask, compute bias from the ring of splat pixels
                   just outside that hole, then apply to that hole only.
                   Best for content with spatially varying bias and the
                   "neutral-color holes look red" symptom: each hole gets
                   its own correction matched to its immediate surroundings.
      'poisson'  - Per-hole Poisson seamless cloning (cv2.seamlessClone).
                   Mathematically removes boundary discontinuity by solving
                   for a gradient field that matches splat at the boundary
                   and inpaint's gradients inside. Most accurate but slow
                   (~3-10 sec per 4K frame depending on hole count and size).

    Parameters
    ----------
    inpaint_video, splat_video : (N, H, W, 3) uint8
    mask_binary_video : (N, H, W) uint8 -- 0 or 255, nonzero = hole
    method : one of 'mean', 'meanstd', 'boundary', 'poisson'

    Returns
    -------
    (N, H, W, 3) uint8 -- bias-corrected inpaint
    """
    method = method.lower()
    if method == "mean":
        return _color_match_mean(inpaint_video, splat_video,
                                  mask_binary_video, min_non_hole_ratio)
    elif method == "meanstd":
        return _color_match_meanstd(inpaint_video, splat_video,
                                     mask_binary_video, min_non_hole_ratio)
    elif method == "boundary":
        return _color_match_boundary(inpaint_video, splat_video,
                                      mask_binary_video)
    elif method == "poisson":
        return _color_match_poisson(inpaint_video, splat_video,
                                     mask_binary_video)
    else:
        raise ValueError(f"unknown color_match method: {method!r}. "
                         f"Choose from: mean, meanstd, boundary, poisson")


def _color_match_mean(
    inpaint_video: np.ndarray,
    splat_video: np.ndarray,
    mask_binary_video: np.ndarray,
    min_non_hole_ratio: float = 0.05,
) -> np.ndarray:
    """Global per-channel mean shift (the original color_match implementation).

    For each frame:
        bias_c = mean(inpaint[non_hole, c]) - mean(splat[non_hole, c])
        inpaint[:, :, c] -= bias_c
    Applied to the whole frame so holes also get corrected.
    """
    N = inpaint_video.shape[0]
    total_px = inpaint_video.shape[1] * inpaint_video.shape[2]
    out = np.empty_like(inpaint_video)
    n_skipped = 0
    biases_log = []

    for t in range(N):
        non_hole = mask_binary_video[t] == 0
        if non_hole.sum() < total_px * min_non_hole_ratio:
            out[t] = inpaint_video[t]
            n_skipped += 1
            continue
        i_frame = inpaint_video[t].astype(np.float32)
        s_frame = splat_video[t].astype(np.float32)
        frame_bias = np.zeros(3, dtype=np.float32)
        for c in range(3):
            frame_bias[c] = i_frame[..., c][non_hole].mean() - s_frame[..., c][non_hole].mean()
            i_frame[..., c] -= frame_bias[c]
        out[t] = np.clip(i_frame, 0, 255).astype(np.uint8)
        biases_log.append(frame_bias)

    if biases_log:
        b = np.array(biases_log)
        print(f"[stage 5 cm/mean] applied to {N - n_skipped}/{N} frames "
              f"(R={b[:,0].mean():+.2f}, G={b[:,1].mean():+.2f}, B={b[:,2].mean():+.2f})")
    else:
        print(f"[stage 5 cm/mean] skipped all {N} frames (insufficient non-hole)")
    return out


def _color_match_meanstd(
    inpaint_video: np.ndarray,
    splat_video: np.ndarray,
    mask_binary_video: np.ndarray,
    min_non_hole_ratio: float = 0.05,
) -> np.ndarray:
    """Reinhard color transfer: per-channel mean AND std matching.

    inpaint' = (inpaint - mean_inp) * (std_splat / std_inp) + mean_splat

    Catches the variance bias as well as the mean bias. Both statistics
    are computed from the non-hole region (which both views agree on
    in ground truth), then applied to the whole inpaint frame.
    """
    N = inpaint_video.shape[0]
    total_px = inpaint_video.shape[1] * inpaint_video.shape[2]
    out = np.empty_like(inpaint_video)
    n_skipped = 0

    for t in range(N):
        non_hole = mask_binary_video[t] == 0
        if non_hole.sum() < total_px * min_non_hole_ratio:
            out[t] = inpaint_video[t]
            n_skipped += 1
            continue
        i_frame = inpaint_video[t].astype(np.float32)
        s_frame = splat_video[t].astype(np.float32)
        for c in range(3):
            i_pix = i_frame[..., c][non_hole]
            s_pix = s_frame[..., c][non_hole]
            i_mean, i_std = i_pix.mean(), i_pix.std()
            s_mean, s_std = s_pix.mean(), s_pix.std()
            if i_std > 1e-6:
                i_frame[..., c] = (i_frame[..., c] - i_mean) * (s_std / i_std) + s_mean
            else:
                i_frame[..., c] -= (i_mean - s_mean)
        out[t] = np.clip(i_frame, 0, 255).astype(np.uint8)

    print(f"[stage 5 cm/meanstd] applied to {N - n_skipped}/{N} frames (Reinhard transfer)")
    return out


def _color_match_boundary(
    inpaint_video: np.ndarray,
    splat_video: np.ndarray,
    mask_binary_video: np.ndarray,
    ring_radius: int = 20,
    min_ring_pixels: int = 100,
) -> np.ndarray:
    """Per-hole local mean shift using boundary ring statistics.

    For each connected component of the mask:
      1. Dilate the hole by `ring_radius` pixels to get a ring around it.
      2. Compute per-channel bias = mean(inpaint[ring]) - mean(splat[ring]).
      3. Subtract that bias from the hole pixels (only).

    Why this works for the user's symptom (neutral-color holes show red,
    color holes don't): each hole gets a correction matched to its OWN
    surroundings. A small gray hole inside a gray background gets a
    correction that brings it exactly to gray, ignoring any other holes
    in the frame that may be in red or blue regions. The "global mean"
    approach in cm/mean averages bias across all hole-adjacent regions,
    so a hole adjacent to gray ends up overcorrected by the bias from
    holes adjacent to red regions.
    """
    N, H, W = mask_binary_video.shape
    out = np.empty_like(inpaint_video)
    ring_kernel = np.ones((ring_radius * 2 + 1, ring_radius * 2 + 1), np.uint8)

    n_components_total = 0
    n_corrected_total = 0
    for t in range(N):
        i_frame = inpaint_video[t].astype(np.float32)
        s_frame = splat_video[t].astype(np.float32)
        mask = mask_binary_video[t]
        if mask.max() == 0:
            out[t] = inpaint_video[t]
            continue

        # Identify connected components of the hole mask
        n_labels, labels = cv2.connectedComponents((mask > 0).astype(np.uint8))
        # label 0 is background; iterate 1..n_labels-1
        for lid in range(1, n_labels):
            hole_pix = labels == lid
            n_components_total += 1
            # Dilate this single hole and subtract it to get the surrounding ring
            single_hole_u8 = hole_pix.astype(np.uint8) * 255
            dilated = cv2.dilate(single_hole_u8, ring_kernel, iterations=1)
            ring = (dilated > 0) & ~hole_pix
            if ring.sum() < min_ring_pixels:
                continue  # ring too small (hole at frame edge or tiny isolated hole)

            # Per-channel local bias from this hole's ring
            for c in range(3):
                bias = i_frame[..., c][ring].mean() - s_frame[..., c][ring].mean()
                i_frame[..., c][hole_pix] -= bias
            n_corrected_total += 1

        out[t] = np.clip(i_frame, 0, 255).astype(np.uint8)

    print(f"[stage 5 cm/boundary] processed {n_components_total} holes "
          f"across {N} frames; corrected {n_corrected_total} "
          f"(skipped {n_components_total - n_corrected_total} with insufficient ring)")
    return out


def _color_match_poisson(
    inpaint_video: np.ndarray,
    splat_video: np.ndarray,
    mask_binary_video: np.ndarray,
    min_hole_pixels: int = 50,
) -> np.ndarray:
    """Per-hole Poisson seamless cloning via cv2.seamlessClone (NORMAL_CLONE).

    For each connected component of the mask:
      cv2.seamlessClone(src=inpaint, dst=splat, mask=hole, center=centroid,
                        flags=cv2.NORMAL_CLONE)

    Poisson blending matches the splat color at the hole boundary exactly
    while preserving the inpaint's gradient field inside, producing a
    mathematically seamless join. Most accurate of the four methods but
    several seconds per 4K frame depending on hole count/size.

    Note: cv2.seamlessClone has a hard runtime cost roughly proportional
    to the hole bounding box area; very small holes (<min_hole_pixels)
    fall back to mean shift to avoid edge-case crashes in OpenCV.
    """
    N, H, W = mask_binary_video.shape
    out = np.empty_like(inpaint_video)

    n_blended = 0
    n_total = 0
    import time
    t0 = time.time()
    for t in range(N):
        inpaint_f = inpaint_video[t]
        splat_f = splat_video[t]
        mask = mask_binary_video[t]
        # Start from splat; we'll Poisson-clone inpaint into the holes.
        result = splat_f.copy()
        if mask.max() == 0:
            out[t] = result
            continue

        n_labels, labels = cv2.connectedComponents((mask > 0).astype(np.uint8))
        for lid in range(1, n_labels):
            hole_pix = labels == lid
            n_total += 1
            if hole_pix.sum() < min_hole_pixels:
                # Too small for seamlessClone; just copy inpaint pixels
                result[hole_pix] = inpaint_f[hole_pix]
                continue
            # Compute centroid
            ys, xs = np.where(hole_pix)
            cy, cx = int(round(ys.mean())), int(round(xs.mean()))
            # seamlessClone needs the mask in uint8, 255 inside, 0 outside
            m = (hole_pix.astype(np.uint8) * 255)
            try:
                result = cv2.seamlessClone(
                    src=inpaint_f, dst=result,
                    mask=m, p=(cx, cy),
                    flags=cv2.NORMAL_CLONE,
                )
                n_blended += 1
            except cv2.error as e:
                # Fall back to direct copy if OpenCV rejects (e.g. hole touches frame edge)
                result[hole_pix] = inpaint_f[hole_pix]

        out[t] = result

    elapsed = time.time() - t0
    print(f"[stage 5 cm/poisson] {n_blended}/{n_total} holes Poisson-blended "
          f"across {N} frames in {elapsed:.1f}s ({elapsed/max(N,1):.2f}s/frame)")
    return out


def _fuse_from_weight(
    splat: np.ndarray,
    inpaint: np.ndarray,
    soft_weight: np.ndarray,
) -> np.ndarray:
    """
    Apply a pre-computed soft weight to blend splat and inpaint.

    Avoids recomputing feather_mask when we already have the weight
    (saves per-frame dilate+blur+dilate on 4K arrays during debug mode).

    Parameters
    ----------
    splat, inpaint : (N, H, W, 3) uint8
    soft_weight    : (N, H, W) float32 in [0, 1]

    Returns
    -------
    (N, H, W, 3) uint8
    """
    N = splat.shape[0]
    out = np.empty_like(splat)
    for t in range(N):
        w = soft_weight[t][..., None]  # (H, W, 1)
        s = splat[t].astype(np.float32)
        i = inpaint[t].astype(np.float32)
        fused = w * i + (1.0 - w) * s
        out[t] = np.clip(fused, 0, 255).astype(np.uint8)
    return out


def _compose_fusion_debug_grid(paths: dict, fps: float, sd_eff: int) -> None:
    """
    Read the four pre/post mp4s written during stage 4-6 debug mode and
    compose a 2x2 debug grid at 4K (each panel 1920x1080):

        row 1 = PRE soft-dilation   | WEIGHT | FUSED
        row 2 = POST soft-dilation  | WEIGHT | FUSED

    Reading happens one video at a time and each is immediately resized to
    panel size, so peak memory stays modest even with long 4K inputs.
    """
    # Panel size: 4K / (2 cols, 2 rows) = 1920x1080
    PW = 1920
    PH = 1080
    GW = PW * 2  # 3840
    GH = PH * 2  # 2160

    def _read_and_resize(path):
        vid, _ = read_video(path)
        N = vid.shape[0]
        out = np.empty((N, PH, PW, 3), dtype=np.uint8)
        for i in range(N):
            out[i] = cv2.resize(vid[i], (PW, PH), interpolation=cv2.INTER_AREA)
        del vid
        gc.collect()
        return out

    print("[stage 5 debug] composing fusion debug grid (2x2 @ 4K)...")
    w_pre = _read_and_resize(paths["soft_weight_pre"])
    w_pst = _read_and_resize(paths["soft_weight_post"])
    f_pre = _read_and_resize(paths["fused_pre"])
    f_pst = _read_and_resize(paths["fused"])

    N = w_pre.shape[0]
    grid = np.zeros((N, GH, GW, 3), dtype=np.uint8)
    for t in range(N):
        # row 1: pre
        grid[t, 0:PH,    0:PW   ] = w_pre[t]
        grid[t, 0:PH,    PW:GW  ] = f_pre[t]
        # row 2: post
        grid[t, PH:GH,   0:PW   ] = w_pst[t]
        grid[t, PH:GH,   PW:GW  ] = f_pst[t]

    # Text labels burned in so they are readable while scrubbing
    font = cv2.FONT_HERSHEY_SIMPLEX
    yellow = (0, 255, 255)
    white = (255, 255, 255)
    for t in range(N):
        # row banners (bottom-left of each row, large)
        cv2.putText(grid[t], "PRE soft-mask-dilation",
                    (20, PH - 20), font, 2.0, yellow, 4, cv2.LINE_AA)
        cv2.putText(grid[t], f"POST soft-mask-dilation (k={sd_eff})",
                    (20, GH - 20), font, 2.0, yellow, 4, cv2.LINE_AA)
        # column headers (top-left of each panel)
        cv2.putText(grid[t], "fusion weight", (20, 55),      font, 1.3, white, 3, cv2.LINE_AA)
        cv2.putText(grid[t], "fused",         (PW + 20, 55), font, 1.3, white, 3, cv2.LINE_AA)

    write_video_ffmpeg(paths["fusion_debug_grid"], grid, fps)
    print(f"[stage 5 debug] debug grid saved: {paths['fusion_debug_grid']}")

    del w_pre, w_pst, f_pre, f_pst, grid
    gc.collect()


# =============================================================================
# Main
# =============================================================================
def main(
    input_video: str,
    save_dir: str = "./outputs_hires_fusion",
    depth_res: int = 1920,
    max_disp: float = 20.0,
    zero_depth: float = 0.0,
    scale_factor: float = 1.0,
    upscale_method: str = "bicubic",
    tile_num: int = 2,
    depth_dilate_size: int = 0,
    mask_dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    soft_mask_dilate_size: int = 0,
    debug_fusion: bool = False,
    color_match: bool = True,
    color_match_method: str = "meanstd",
    debug_color_match: bool = False,
    full_param_names: bool = False,
    skip_existing: bool = True,
    # ---- v2 additions: depth-model identity for suffix matching ----
    # When defaults (depth_model='depthcrafter'), suffix is byte-equal to the
    # legacy build_param_suffix output, so existing pipelines keep working.
    depth_model: str = "depthcrafter",
    dav2_size: str = "large",
    depth_path: str = None,
):
    input_video = str(input_video)
    save_dir = str(save_dir)
    stem = Path(input_video).stem

    # Two suffixes: upstream (stage 1-2 / stage 3 inputs -- feather params
    # NOT included, since those stages don't depend on feather tuning)
    # vs stage 4-6 outputs (all fusion params including feather + sd included).
    # When all feather params are at defaults and sd=0, both suffixes match
    # the pre-feature behavior.
    suffix_upstream = build_param_suffix_v2(
        depth_model=depth_model,
        dav2_size=dav2_size,
        depth_path=depth_path,
        max_disp=max_disp, depth_res=depth_res,
        upscale_method=upscale_method, tile_num=tile_num,
        depth_dilate_size=depth_dilate_size,
        zero_depth=zero_depth, scale_factor=scale_factor,
        full=full_param_names, include_fusion=False,
    )
    suffix_456 = build_param_suffix_v2(
        depth_model=depth_model,
        dav2_size=dav2_size,
        depth_path=depth_path,
        max_disp=max_disp, depth_res=depth_res,
        upscale_method=upscale_method, tile_num=tile_num,
        depth_dilate_size=depth_dilate_size,
        zero_depth=zero_depth, scale_factor=scale_factor,
        mask_dilate_size=mask_dilate_size,
        blur_ksize=blur_ksize,
        blur_sigma=blur_sigma,
        soft_mask_dilate_size=soft_mask_dilate_size,
        color_match=color_match,
        color_match_method=color_match_method,
        full=full_param_names, include_fusion=True,
    )
    paths = stage_paths(save_dir, stem, suffix_upstream, suffix_456=suffix_456)

    # Check Stage 1-2 and Stage 3 outputs exist
    needed = ["warped", "mask", "stage12_meta", "inpaint_sbs"]
    missing = [p for p in needed if not os.path.exists(paths[p])]
    if missing:
        raise FileNotFoundError(
            f"Stage 4-6 needs Stage 1-2 and Stage 3 outputs. Missing: "
            f"{[paths[p] for p in missing]}"
        )

    is_sd_on = bool(soft_mask_dilate_size) and int(soft_mask_dilate_size) > 0
    want_debug = bool(debug_fusion) and is_sd_on

    # skip_existing: when debug is on, require all debug files to be present too
    required = [paths["final"]]
    if want_debug:
        required += [
            paths["soft_weight_pre"], paths["soft_weight_post"],
            paths["fused_pre"], paths["fused"],
            paths["fusion_debug_grid"],
        ]
    if skip_existing and all(os.path.exists(p) for p in required):
        print(f"[stage 4-6 SKIP] all outputs exist for {stem}")
        return 0

    meta = read_meta(paths["stage12_meta"])
    H, W, fps, N = meta["H"], meta["W"], meta["fps"], meta["N"]
    print(f"[stage 4-6] meta: {N} frames @ {H}x{W} @ {fps:.2f} fps")

    # Stage 4: upsample inpaint 1920 -> 4K
    print(f"[stage 4] upsample inpaint -> 4K ({upscale_method})")
    inpaint_sbs, _ = read_video(paths["inpaint_sbs"])
    inpaint_right_lo = _extract_right_from_sbs(inpaint_sbs)
    del inpaint_sbs
    print(f"[stage 4] inpaint_right_lo: {inpaint_right_lo.shape}")
    inpaint_right_4k = _upsample_video(inpaint_right_lo, H, W, method=upscale_method)
    del inpaint_right_lo

    # Stage 5: feather fusion
    # Skip logic:
    #   non-debug: skip if paths["fused"] exists
    #   debug:     skip only if ALL of {fused, fused_pre, soft_weight_pre,
    #              soft_weight_post} exist
    stage5_outputs = [paths["fused"]]
    if want_debug:
        stage5_outputs += [
            paths["fused_pre"], paths["soft_weight_pre"], paths["soft_weight_post"],
        ]
    stage5_done = skip_existing and all(os.path.exists(p) for p in stage5_outputs)

    if stage5_done:
        print(f"[stage 5 SKIP] all fusion outputs exist")
        fused_4k, _ = read_video(paths["fused"])
    else:
        if want_debug:
            print(f"[stage 5] debug fusion: computing both PRE (sd=0) and "
                  f"POST (sd={soft_mask_dilate_size}) fusion weights + fused")
        else:
            print(f"[stage 5] feather fusion "
                  f"(dilate={mask_dilate_size}, blur={blur_ksize}, sigma={blur_sigma}, "
                  f"sd={soft_mask_dilate_size})")

        warped_4k, _ = read_video(paths["warped"])
        mask_rgb, _ = read_video(paths["mask"])
        mask_binary = (mask_rgb[..., 0] > 127).astype(np.uint8) * 255
        del mask_rgb

        # Optional: VAE/SVD bias correction.
        # SVD's autoencoder introduces a per-frame R+/B- mean shift on
        # reconstructed pixels. The non-hole region in inpaint should match
        # the same region in splat (both come from the same source pixels);
        # any difference is pure VAE bias. Subtracting that bias from the
        # entire inpaint frame transfers the correction to hole pixels too,
        # eliminating the warm tint that otherwise looks out of place
        # against the splat background.

        # If debug requested, snapshot the inpaint_right_4k tensor BEFORE
        # color_match so the raw SVD output can be measured separately from
        # the post-correction output. (Note: cm_pre is independent of
        # color_match_method so it's the same file across a method sweep.)
        if debug_color_match:
            if skip_existing and os.path.exists(paths["cm_pre"]):
                print(f"[stage 5 debug_cm] skip-existing: {paths['cm_pre']}")
            else:
                print(f"[stage 5 debug_cm] saving raw SVD output: {paths['cm_pre']}")
                write_video_ffmpeg(paths["cm_pre"], inpaint_right_4k, fps)

        if color_match:
            print(f"[stage 5] color_match: ON (method={color_match_method})")
            inpaint_right_4k = _apply_color_match(
                inpaint_right_4k, warped_4k, mask_binary,
                method=color_match_method,
            )

            # Save post-correction version for the same reason. Filename
            # uses the full stage 4-6 suffix because the result varies with
            # color_match_method.
            if debug_color_match:
                if skip_existing and os.path.exists(paths["cm_post"]):
                    print(f"[stage 5 debug_cm] skip-existing: {paths['cm_post']}")
                else:
                    print(f"[stage 5 debug_cm] saving post-correction: {paths['cm_post']}")
                    write_video_ffmpeg(paths["cm_post"], inpaint_right_4k, fps)
        elif debug_color_match:
            # color_match off: cm_post == cm_pre (no correction applied).
            # Don't waste disk on a duplicate; just log it.
            print(f"[stage 5 debug_cm] color_match=False, post == pre (no separate file)")

        if want_debug:
            # Compute soft weight WITHOUT soft-mask dilation (baseline)
            print(f"[stage 5 debug] building pre-dilation fusion weight")
            weight_pre = _build_weight_video(
                mask_binary,
                mask_dilate_size=mask_dilate_size,
                blur_ksize=blur_ksize, blur_sigma=blur_sigma,
                soft_mask_dilate_size=0,
            )
            write_video_ffmpeg(paths["soft_weight_pre"],
                               _weight_to_vis_u8(weight_pre), fps)

            # Compute soft weight WITH soft-mask dilation (the "post" weight
            # that will actually be used for the canonical fused output)
            print(f"[stage 5 debug] building post-dilation fusion weight "
                  f"(sd={soft_mask_dilate_size})")
            weight_post = _build_weight_video(
                mask_binary,
                mask_dilate_size=mask_dilate_size,
                blur_ksize=blur_ksize, blur_sigma=blur_sigma,
                soft_mask_dilate_size=soft_mask_dilate_size,
            )
            write_video_ffmpeg(paths["soft_weight_post"],
                               _weight_to_vis_u8(weight_post), fps)

            # Fuse with each weight
            print(f"[stage 5 debug] fusing with pre weight")
            fused_pre_4k = _fuse_from_weight(warped_4k, inpaint_right_4k, weight_pre)
            write_video_ffmpeg(paths["fused_pre"], fused_pre_4k, fps)
            del fused_pre_4k, weight_pre

            print(f"[stage 5 debug] fusing with post weight")
            fused_4k = _fuse_from_weight(warped_4k, inpaint_right_4k, weight_post)
            write_video_ffmpeg(paths["fused"], fused_4k, fps)
            del weight_post
        else:
            # Non-debug path: single fusion with the user-specified sd
            fused_4k = fuse_video(
                warped_4k, inpaint_right_4k, mask_binary,
                mask_dilate_size=mask_dilate_size,
                blur_ksize=blur_ksize,
                blur_sigma=blur_sigma,
                soft_mask_dilate_size=soft_mask_dilate_size,
            )
            write_video_ffmpeg(paths["fused"], fused_4k, fps)

        print(f"[stage 5] fused written: {paths['fused']}")
        del warped_4k, mask_binary

    del inpaint_right_4k

    # Debug grid compose: re-reads the four debug mp4s from disk, downsamples,
    # composes a 2x2 grid. Kept after stage 5 so we can also skip it
    # independently if the grid already exists.
    if want_debug and not (skip_existing and os.path.exists(paths["fusion_debug_grid"])):
        # Need fused_4k out of the way to free memory before compose
        fused_keep = fused_4k
        del fused_4k
        gc.collect()
        _compose_fusion_debug_grid(paths, fps, int(soft_mask_dilate_size) | 1)
        fused_4k = fused_keep
        del fused_keep

    # Stage 6: half-width SBS
    print("[stage 6] half-width SBS compose")
    rgb_4k, _ = read_video(input_video, N)
    if rgb_4k.shape[0] > N:
        rgb_4k = rgb_4k[:N]
    sbs = _compose_halfwidth_sbs(rgb_4k, fused_4k)
    write_video_ffmpeg(paths["final"], sbs, fps)

    print(f"\n[stage 4-6 DONE] {stem}")
    print(f"  fused right:  {paths['fused']}")
    print(f"  final SBS:    {paths['final']}")
    if want_debug:
        print(f"  weight (pre):   {paths['soft_weight_pre']}")
        print(f"  weight (post):  {paths['soft_weight_post']}")
        print(f"  fused  (pre):   {paths['fused_pre']}")
        print(f"  debug grid:     {paths['fusion_debug_grid']}")
    return 0


if __name__ == "__main__":
    Fire(main)
