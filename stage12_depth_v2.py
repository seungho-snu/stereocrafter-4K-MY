"""
Stage 1-2 v2: Pluggable depth + 4K forward-warp splat.

Identical responsibility to stage12_depth_splat.py, but the depth source
is selected via --depth_model. All splat / dilate / debug-grid / write
logic is reused unchanged.

Outputs are filename-compatible with stage12_depth_splat.py when
--depth_model=depthcrafter is used (the default), so existing pipelines
keep working without changes. For dav2 / external the filenames carry
an extra `_dm{name}` suffix bit so different depth backends do not
clobber each other's outputs.

Inputs (CLI flags via Fire):
    --input_video PATH
    --save_dir PATH                       (default ./outputs_hires_fusion)

    Depth-model dispatch:
    --depth_model {depthcrafter|dav2|external}   default: depthcrafter

    DepthCrafter-only:
    --depth_res N                         (default 1920, native long-side)
    --pre_trained_path PATH               (SVD weights)
    --depthcrafter_path PATH              (DepthCrafter UNet weights)

    DAv2-only:
    --dav2_size {small|base|large|giant}  default: large
    --dav2_backend {native|hf}            default: native (submodule path)
    --dav2_checkpoint PATH                native: defaults to weights/depth_anything_v2_<enc>.pth
    --dav2_input_size N                   short-side target, 14-multiple snap (default: 1078)
                                          Mirrors DAv2 official `--image-size`.
    --temporal_sigma N                    default: 0 for depthcrafter, recommend 1.5 for dav2

    External-only:
    --depth_path PATH                     .npz file OR directory of .npy/.png frames
    --invert_depth BOOL                   set True if source is metric depth (meters)
    --temporal_sigma N                    same as above; default 0

    Common (splat + dilation):
    --max_disp N                          (default 20)
    --depth_dilate_size N                 (default 0; try 5/7/11)
    --debug_dilation BOOL
    --upscale_method {bicubic|lanczos|bilinear|area}
    --tile_num N
    --process_length N                    (-1 = full)
    --splat_batch_size N
    --skip_existing BOOL                  (default True)

Outputs (always 4 base files, plus optional debug):
    <stem>_stage2_4k_warped<suffix>.mp4         (input to Stage 5 fuse)
    <stem>_stage2_4k_mask<suffix>.mp4
    <stem>_stage2_depthvis<suffix>.mp4          (input to Stage 3 grid TR)
    <stem>_stage2_meta<suffix>.txt              (H/W/fps/N)

    [if debug_dilation AND depth_dilate_size>0]
    <stem>_stage2_depthvis_predilate<suffix>.mp4
    <stem>_stage2_4k_warped_predilate<suffix>.mp4
    <stem>_stage2_4k_mask_predilate<suffix>.mp4
    <stem>_stage2_dilate_debug_grid<suffix>.mp4

CLAUDE.md compliance
--------------------
- This is a NEW stage script ("새 stage 스크립트 추가" allowed pattern).
- The original stage12_depth_splat.py is left untouched.
- Upstream depth_splatting_inference.py / inpainting_inference.py untouched.
- 3-stage split preserved.
- Grid 128-multiple rule unaffected (Stage 3's concern, not this file).
"""

from __future__ import annotations
import os
import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2
import torch
import torch.nn as nn
from fire import Fire

from hires_utils import (
    build_param_suffix_v2, stage_paths,
    write_video_ffmpeg, write_meta, read_video,
)
from depth_providers import make_provider


# =============================================================================
# 4K Forward-Warp -- copied verbatim from stage12_depth_splat.py to keep this
# file self-contained without modifying the original module.
# =============================================================================
class _ForwardWarpStereo(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        from Forward_Warp import forward_warp
        self.eps = eps
        self.fw = forward_warp()

    def forward(self, im, disp):
        im = im.contiguous()
        disp = disp.contiguous()
        weights = disp - disp.min()
        weights = (1.414) ** weights
        flow = -disp.squeeze(1)
        dummy = torch.zeros_like(flow, requires_grad=False)
        flow = torch.stack((flow, dummy), dim=-1)

        res_accum = self.fw(im * weights, flow)
        mask = self.fw(weights, flow).clamp_(min=self.eps)
        res = res_accum / mask

        ones = torch.ones_like(disp, requires_grad=False)
        occ = self.fw(ones, flow).clamp_(0.0, 1.0)
        occ = 1.0 - occ
        return res, occ


def _run_splat_4k(rgb_frames, depth_4k, max_disp, batch_size=4,
                  zero_depth=0.0, scale_factor=1.0):
    N, H, W, _ = rgb_frames.shape
    warper = _ForwardWarpStereo().cuda()
    warped = np.empty_like(rgb_frames)
    mask = np.zeros((N, H, W), dtype=np.uint8)
    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        ims = torch.from_numpy(rgb_frames[i:j].astype(np.float32) / 255.0) \
                   .permute(0, 3, 1, 2).cuda()
        d = torch.from_numpy(depth_4k[i:j]).unsqueeze(1).float().cuda()
        # Generalized depth-to-disparity mapping (legacy: (d*2-1)*max_disp)
        d = (d - zero_depth) * scale_factor * max_disp
        with torch.no_grad():
            w_ims, occ = warper(ims, d)
        w_np = (w_ims.clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
        m_np = (occ.squeeze(1).cpu().numpy() > 0.5).astype(np.uint8) * 255
        warped[i:j] = w_np
        mask[i:j] = m_np
        del ims, d, w_ims, occ
        torch.cuda.empty_cache()
        gc.collect()
    return warped, mask


# =============================================================================
# Dilation + debug helpers (verbatim from stage12_depth_splat.py)
# =============================================================================
def _dilate_depth_inplace(depth_4k: np.ndarray, depth_dilate_size: int) -> int:
    k = int(depth_dilate_size) | 1
    kernel = np.ones((k, k), np.uint8)
    for i in range(depth_4k.shape[0]):
        depth_4k[i] = cv2.dilate(depth_4k[i], kernel, iterations=1)
    return k


def _depth_to_vis_u8(depth: np.ndarray) -> np.ndarray:
    from dependency.DepthCrafter.depthcrafter.utils import vis_sequence_depth
    vis = vis_sequence_depth(depth)
    return np.clip(vis * 255.0, 0, 255).astype(np.uint8)


def _compose_dilation_debug_grid(paths: dict, fps: float, k_eff: int) -> None:
    PW, PH = 1280, 1080
    GW, GH = PW * 3, PH * 2

    def _read_and_resize(path):
        vid, _ = read_video(path)
        N = vid.shape[0]
        out = np.empty((N, PH, PW, 3), dtype=np.uint8)
        for i in range(N):
            out[i] = cv2.resize(vid[i], (PW, PH), interpolation=cv2.INTER_AREA)
        del vid
        gc.collect()
        return out

    print("[stage 2 debug] composing dilation debug grid (2x3 @ 4K)...")
    dv_pre  = _read_and_resize(paths["depthvis_pre"])
    dv_post = _read_and_resize(paths["depthvis"])
    ma_pre  = _read_and_resize(paths["mask_pre"])
    ma_post = _read_and_resize(paths["mask"])
    wa_pre  = _read_and_resize(paths["warped_pre"])
    wa_post = _read_and_resize(paths["warped"])

    N = dv_pre.shape[0]
    grid = np.zeros((N, GH, GW, 3), dtype=np.uint8)
    for t in range(N):
        grid[t,  0:PH,    0:PW    ] = dv_pre[t]
        grid[t,  0:PH,    PW:2*PW ] = ma_pre[t]
        grid[t,  0:PH,    2*PW:GW ] = wa_pre[t]
        grid[t, PH:GH,    0:PW    ] = dv_post[t]
        grid[t, PH:GH,    PW:2*PW ] = ma_post[t]
        grid[t, PH:GH,    2*PW:GW ] = wa_post[t]

    font = cv2.FONT_HERSHEY_SIMPLEX
    yellow = (0, 255, 255)
    white = (255, 255, 255)
    for t in range(N):
        cv2.putText(grid[t], "PRE-DILATION", (20, PH - 20), font, 1.6, yellow, 3, cv2.LINE_AA)
        cv2.putText(grid[t], f"POST-DILATION (k={k_eff})", (20, GH - 20), font, 1.6, yellow, 3, cv2.LINE_AA)
        cv2.putText(grid[t], "depth_vis", (20, 50),         font, 1.0, white, 2, cv2.LINE_AA)
        cv2.putText(grid[t], "mask",      (PW + 20, 50),    font, 1.0, white, 2, cv2.LINE_AA)
        cv2.putText(grid[t], "warped",    (2*PW + 20, 50),  font, 1.0, white, 2, cv2.LINE_AA)

    write_video_ffmpeg(paths["dilate_debug_grid"], grid, fps)
    print(f"[stage 2 debug] debug grid saved: {paths['dilate_debug_grid']}")
    del dv_pre, dv_post, ma_pre, ma_post, wa_pre, wa_post, grid
    gc.collect()


# =============================================================================
# Main
# =============================================================================
def main(
    input_video: str,
    save_dir: str = "./outputs_hires_fusion",

    # ---- depth-model dispatch ----
    depth_model: str = "depthcrafter",          # depthcrafter | dav2 | external

    # ---- DepthCrafter-only ----
    depth_res: int = 1920,
    pre_trained_path: str = "./weights/stable-video-diffusion-img2vid-xt-1-1",
    depthcrafter_path: str = "./weights/DepthCrafter",

    # ---- DAv2-only ----
    dav2_size: str = "large",                   # small | base | large | giant
    dav2_backend: str = "native",               # native | hf
    dav2_checkpoint: str = None,
    dav2_input_size: int = 1078,                # short-side target (DAv2 convention)

    # ---- External-only ----
    depth_path: str = None,
    invert_depth: bool = False,

    # ---- per-frame estimator quality knob (DAv2/external) ----
    temporal_sigma: float = 0.0,

    # ---- splat / suffix params ----
    max_disp: float = 20.0,
    zero_depth: float = 0.0,
    scale_factor: float = 1.0,
    upscale_method: str = "bicubic",
    tile_num: int = 2,
    depth_dilate_size: int = 0,
    debug_dilation: bool = False,
    full_param_names: bool = False,
    process_length: int = -1,
    splat_batch_size: int = 4,
    skip_existing: bool = True,
):
    input_video = str(input_video)
    save_dir = str(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    stem = Path(input_video).stem

    # Fail-fast: --input_video must point to an existing regular file. Without
    # this guard, a directory would propagate down to decord.VideoReader and
    # produce a confusing 'ERROR opening: <path>, Is a directory'.
    if not os.path.exists(input_video):
        raise FileNotFoundError(f"--input_video does not exist: {input_video}")
    if os.path.isdir(input_video):
        raise IsADirectoryError(
            f"--input_video is a directory, not a video file: {input_video}\n"
            f"  stage12_depth_v2.py expects a single video file path. For folders "
            f"use batch_hires_fusion.sh instead."
        )
    if not os.path.isfile(input_video):
        raise ValueError(f"--input_video is not a regular file: {input_video}")

    # Build the v2 suffix that includes depth-model identity
    suffix = build_param_suffix_v2(
        depth_model=depth_model,
        dav2_size=dav2_size,
        depth_path=depth_path,
        max_disp=max_disp, depth_res=depth_res,
        upscale_method=upscale_method, tile_num=tile_num,
        depth_dilate_size=depth_dilate_size,
        zero_depth=zero_depth, scale_factor=scale_factor,
        full=full_param_names, include_fusion=False,
    )
    paths = stage_paths(save_dir, stem, suffix)

    is_dilation_on = bool(depth_dilate_size) and int(depth_dilate_size) > 0
    want_debug = bool(debug_dilation) and is_dilation_on

    required = [paths["warped"], paths["mask"], paths["depthvis"], paths["stage12_meta"]]
    if want_debug:
        required += [paths["depthvis_pre"], paths["warped_pre"],
                     paths["mask_pre"], paths["dilate_debug_grid"]]
    if skip_existing and all(os.path.exists(p) for p in required):
        print(f"[stage 1-2 v2 SKIP] all outputs exist for {stem} (depth_model={depth_model})")
        return 0

    print(f"[stage 1-2 v2] input: {input_video}")
    print(f"[stage 1-2 v2] depth_model: {depth_model}, suffix: {suffix!r}")

    # Read input 4K video
    rgb_4k, fps = read_video(input_video, process_length)
    N, H, W, _ = rgb_4k.shape
    print(f"[stage 1-2 v2] {N} frames @ {H}x{W} @ {fps:.2f} fps")

    # ---- Build provider and run depth ----
    provider_args = SimpleNamespace(
        depth_model=depth_model,
        depth_res=depth_res,
        depthcrafter_path=depthcrafter_path,
        pre_trained_path=pre_trained_path,
        dav2_size=dav2_size,
        dav2_backend=dav2_backend,
        dav2_checkpoint=dav2_checkpoint,
        dav2_input_size=dav2_input_size,
        depth_path=depth_path,
        invert_depth=invert_depth,
        temporal_sigma=temporal_sigma,
    )
    provider = make_provider(provider_args)

    depth_4k, depth_vis_raw_f32, fps_p, n_p = provider.get_depth(
        input_video, H, W, process_length=process_length,
    )
    if n_p != N:
        print(f"[stage 1-2 v2] frame count adjusted: {N} -> {n_p}")
        rgb_4k = rgb_4k[:n_p]
        N = n_p

    # ---- Debug branch: save pre-dilation outputs BEFORE mutating depth ----
    if want_debug:
        print(f"[stage 2 debug] saving pre-dilation depth_vis, warped, mask")
        pre_vis_u8 = np.clip(depth_vis_raw_f32 * 255.0, 0, 255).astype(np.uint8)
        write_video_ffmpeg(paths["depthvis_pre"], pre_vis_u8, fps)
        del pre_vis_u8
        gc.collect()

        print(f"[stage 2 debug] pre-dilation 4K splat (max_disp={max_disp}, zero_depth={zero_depth}, scale_factor={scale_factor})")
        warped_pre, mask_pre = _run_splat_4k(
            rgb_4k, depth_4k, max_disp, splat_batch_size,
            zero_depth=zero_depth, scale_factor=scale_factor,
        )
        write_video_ffmpeg(paths["warped_pre"], warped_pre, fps)
        write_video_ffmpeg(paths["mask_pre"], np.stack([mask_pre]*3, axis=-1), fps)
        del warped_pre, mask_pre
        gc.collect()

    # ---- Dilate in place (if enabled) ----
    k_eff = 0
    if is_dilation_on:
        k_eff = _dilate_depth_inplace(depth_4k, depth_dilate_size)
        print(f"[stage 1.5] depth dilated in place with {k_eff}x{k_eff} kernel")
        depth_vis_u8 = _depth_to_vis_u8(depth_4k)
    else:
        depth_vis_u8 = np.clip(depth_vis_raw_f32 * 255.0, 0, 255).astype(np.uint8)
    del depth_vis_raw_f32
    gc.collect()

    # ---- Stage 2: final 4K forward warp ----
    print(f"[stage 2] 4K splat (max_disp={max_disp}, zero_depth={zero_depth}, scale_factor={scale_factor})"
          + (' [post-dilation]' if is_dilation_on else ''))
    warped_4k, mask_4k = _run_splat_4k(
        rgb_4k, depth_4k, max_disp, splat_batch_size,
        zero_depth=zero_depth, scale_factor=scale_factor,
    )

    write_video_ffmpeg(paths["warped"], warped_4k, fps)
    write_video_ffmpeg(paths["mask"], np.stack([mask_4k]*3, axis=-1), fps)
    write_video_ffmpeg(paths["depthvis"], depth_vis_u8, fps)
    write_meta(paths["stage12_meta"], H=H, W=W, fps=fps, N=N)

    del warped_4k, mask_4k, depth_vis_u8, depth_4k, rgb_4k
    gc.collect()

    if want_debug:
        _compose_dilation_debug_grid(paths, fps, k_eff)

    print(f"[stage 1-2 v2 DONE] {stem}")
    print(f"  warped:   {paths['warped']}")
    print(f"  mask:     {paths['mask']}")
    print(f"  depthvis: {paths['depthvis']}")
    print(f"  meta:     {paths['stage12_meta']}")
    if want_debug:
        print(f"  depthvis (pre):  {paths['depthvis_pre']}")
        print(f"  warped   (pre):  {paths['warped_pre']}")
        print(f"  mask     (pre):  {paths['mask_pre']}")
        print(f"  debug grid:      {paths['dilate_debug_grid']}")
    return 0


if __name__ == "__main__":
    Fire(main)
