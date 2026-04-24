"""
Stage 4-5-6: Upsample inpainted right view to 4K, feather-fuse with warped
right view, compose half-width SBS.

Runs as an INDEPENDENT process. Pure CPU (numpy/cv2). No CUDA needed.

Inputs:
    --input_video, --save_dir, (suffix determinant params)
    --upscale_method {bicubic, lanczos, bilinear}
    --dilate_size, --blur_ksize, --blur_sigma

Outputs:
    <stem>_stage5_4k_fused_right<suffix>.mp4
    <stem>_final_sbs_halfwidth<suffix>.mp4
"""

from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import cv2
from fire import Fire

from hires_utils import (
    build_param_suffix, stage_paths, INTERP_MAP,
    read_video, write_video_ffmpeg, read_meta,
)
from fusion import fuse_video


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
    """
    assert left_4k.shape == right_4k.shape, (
        f"left {left_4k.shape} vs right {right_4k.shape}"
    )
    N, H, W, _ = left_4k.shape
    W_half = W // 2
    out = np.empty((N, H, W, 3), dtype=np.uint8)
    for t in range(N):
        l_half = cv2.resize(left_4k[t],  (W_half, H), interpolation=cv2.INTER_CUBIC)
        r_half = cv2.resize(right_4k[t], (W_half, H), interpolation=cv2.INTER_CUBIC)
        out[t, :, :W_half] = l_half
        out[t, :, W_half:W] = r_half
    return out


def main(
    input_video: str,
    save_dir: str = "./outputs_hires_fusion",
    depth_res: int = 1920,
    max_disp: float = 20.0,
    upscale_method: str = "bicubic",
    tile_num: int = 2,
    depth_dilate_size: int = 0,
    dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    skip_existing: bool = True,
):
    input_video = str(input_video)
    save_dir = str(save_dir)
    stem = Path(input_video).stem
    suffix = build_param_suffix(
        max_disp=max_disp, depth_res=depth_res,
        upscale_method=upscale_method, tile_num=tile_num,
        depth_dilate_size=depth_dilate_size,
    )
    paths = stage_paths(save_dir, stem, suffix)

    # Check Stage 1-2 and Stage 3 outputs exist
    needed = ["warped", "mask", "stage12_meta", "inpaint_sbs"]
    missing = [p for p in needed if not os.path.exists(paths[p])]
    if missing:
        raise FileNotFoundError(
            f"Stage 4-6 needs Stage 1-2 and Stage 3 outputs. Missing: "
            f"{[paths[p] for p in missing]}"
        )

    if skip_existing and os.path.exists(paths["final"]):
        print(f"[stage 4-6 SKIP] final exists: {paths['final']}")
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
    if skip_existing and os.path.exists(paths["fused"]):
        print(f"[stage 5 SKIP] fused exists: {paths['fused']}")
        fused_4k, _ = read_video(paths["fused"])
    else:
        print(f"[stage 5] feather fusion "
              f"(dilate={dilate_size}, blur={blur_ksize}, sigma={blur_sigma})")
        warped_4k, _ = read_video(paths["warped"])
        mask_rgb, _ = read_video(paths["mask"])
        mask_4k = (mask_rgb[..., 0] > 127).astype(np.uint8) * 255
        del mask_rgb

        fused_4k = fuse_video(
            warped_4k, inpaint_right_4k, mask_4k,
            dilate_size=dilate_size,
            blur_ksize=blur_ksize,
            blur_sigma=blur_sigma,
        )
        write_video_ffmpeg(paths["fused"], fused_4k, fps)
        print(f"[stage 5] fused written: {paths['fused']}")
        del warped_4k, mask_4k

    del inpaint_right_4k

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
    return 0


if __name__ == "__main__":
    Fire(main)
