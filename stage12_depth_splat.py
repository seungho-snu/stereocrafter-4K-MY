"""
Stage 1-2: DepthCrafter + 4K forward-warp splat.

Runs as an INDEPENDENT process so that when it exits, its CUDA context is
fully torn down by the OS. The next stage starts with a clean GPU.

Inputs:
    --input_video          : single .mp4 (batch wrapper calls this per file)
    --save_dir             : output directory
    --depth_res            : DepthCrafter long-side (1920 default)
    --max_disp             : disparity scale
    --process_length       : -1 for full video
    weights paths          : pre_trained_path, depthcrafter_path

Outputs:
    <stem>_stage2_4k_warped<suffix>.mp4     -- 4K right view (has holes)
    <stem>_stage2_4k_mask<suffix>.mp4       -- 4K occlusion mask (3-ch replicated)
    <stem>_stage2_depthvis<suffix>.mp4      -- 4K depth visualization (for stage 3 grid)
    <stem>_stage2_meta<suffix>.txt          -- H, W, fps, N for downstream stages
"""

from __future__ import annotations
import os
import sys
import gc
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from fire import Fire
from decord import VideoReader, cpu

from hires_utils import (
    build_param_suffix, stage_paths,
    write_video_ffmpeg, write_meta,
)


# =============================================================================
# DepthCrafter wrapper
# =============================================================================
def _run_depthcrafter(
    input_video: str,
    depthcrafter_path: str,
    pre_trained_path: str,
    depth_res: int,
    process_length: int,
    target_h: int,
    target_w: int,
):
    """DepthCrafter at depth_res, then bicubic-upsample depth to 4K.

    Returns (depth_up, vis_f32, fps, n). `depth_up` is normalized to [0, 1]
    and is NOT dilated -- dilation is handled by the caller so that the
    pre-dilation depth can optionally be kept for debug visualization.
    `vis_f32` is the colorized depth of the pre-dilation (raw) depth.
    """
    from dependency.DepthCrafter.depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
    from dependency.DepthCrafter.depthcrafter.unet import (
        DiffusersUNetSpatioTemporalConditionModelDepthCrafter,
    )
    from dependency.DepthCrafter.depthcrafter.utils import vis_sequence_depth
    from diffusers.training_utils import set_seed

    vid = VideoReader(input_video, ctx=cpu(0))
    oh, ow = vid.get_batch([0]).shape[1:3]
    fps = float(vid.get_avg_fps())
    scale = depth_res / max(oh, ow)
    h = round(oh * scale / 64) * 64
    w = round(ow * scale / 64) * 64
    vid2 = VideoReader(input_video, ctx=cpu(0), width=w, height=h)
    n = len(vid2) if process_length < 0 else min(process_length, len(vid2))
    frames = vid2.get_batch(list(range(n))).asnumpy().astype("float32") / 255.0
    print(f"[stage1 DepthCrafter] {oh}x{ow} -> depth_res {h}x{w}, frames={n}")

    set_seed(42)
    unet = DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
        depthcrafter_path, low_cpu_mem_usage=True, torch_dtype=torch.float16,
    )
    pipe = DepthCrafterPipeline.from_pretrained(
        pre_trained_path, unet=unet, torch_dtype=torch.float16, variant="fp16",
    )
    pipe.enable_model_cpu_offload()
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception as e:
        print(f"[stage1] xformers not enabled: {e}")
    pipe.enable_attention_slicing()

    with torch.inference_mode():
        res = pipe(
            frames, height=frames.shape[1], width=frames.shape[2],
            output_type="np", guidance_scale=1.2, num_inference_steps=8,
            window_size=70, overlap=25,
        ).frames[0]

    depth_low = res.sum(-1) / res.shape[-1]  # (N, h, w)

    t = torch.from_numpy(depth_low).unsqueeze(1).float().contiguous().cuda()
    t_up = F.interpolate(t, size=(target_h, target_w), mode="bicubic", align_corners=False)
    depth_up = t_up.cpu().numpy()[:, 0]

    depth_up = (depth_up - depth_up.min()) / (depth_up.max() - depth_up.min() + 1e-8)

    vis = vis_sequence_depth(depth_up)  # (N, H, W, 3) float32 [0, 1], pre-dilation

    del pipe, unet, t, t_up
    torch.cuda.empty_cache()
    gc.collect()
    return depth_up, vis, fps, n


# =============================================================================
# 4K Forward-Warp
# =============================================================================
class _ForwardWarpStereo(nn.Module):
    """Local copy of StereoCrafter's ForwardWarpStereo with occlusion map."""

    def __init__(self, eps=1e-6):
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
        occ = 1.0 - occ  # 1.0 = hole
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
        # Generalized depth-to-disparity mapping:
        #     disp = (d - zero_depth) * scale_factor * max_disp
        # Default zero_depth=0.0, scale_factor=1.0 = pure pop-out:
        #     disp = d * max_disp,  range [0, max_disp]
        # Legacy formula (d * 2 - 1) * max_disp requires explicit override:
        #     --zero_depth 0.5 --scale_factor 2.0
        # zero_depth = depth value mapped to disp=0 (screen plane / convergence)
        # scale_factor = depth-to-disp slope multiplier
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
# Dilation + debug helpers
# =============================================================================
def _dilate_depth_inplace(depth_4k: np.ndarray, depth_dilate_size: int) -> int:
    """
    Per-frame grayscale max-filter (cv2.dilate on float32) applied in-place.
    Returns the effective (odd-forced) kernel size actually used.

    Rationale: bicubic upsample creates soft ramps at object silhouettes.
    Those ramp pixels have intermediate depth values and get forward-warped
    to intermediate positions, producing "smeared" boundary pixels. Dilating
    promotes ramp pixels to full foreground depth so the silhouette warps
    cleanly at the cost of a ceil(k/2) px foreground bleed.
    """
    k = int(depth_dilate_size) | 1  # force odd
    kernel = np.ones((k, k), np.uint8)
    for i in range(depth_4k.shape[0]):
        depth_4k[i] = cv2.dilate(depth_4k[i], kernel, iterations=1)
    return k


def _depth_to_vis_u8(depth: np.ndarray) -> np.ndarray:
    """(N, H, W) float32 in [0,1] -> (N, H, W, 3) uint8 colorized depth."""
    from dependency.DepthCrafter.depthcrafter.utils import vis_sequence_depth
    vis = vis_sequence_depth(depth)  # float32 [0, 1]
    return np.clip(vis * 255.0, 0, 255).astype(np.uint8)


def _compose_dilation_debug_grid(paths: dict, fps: float, k_eff: int) -> None:
    """
    Read the six pre/post mp4s written during stage 1-2 and compose a 2x3
    debug grid at 4K (each panel 1280x1080):

        row 1 = PRE-DILATION  | depth_vis | mask | warped
        row 2 = POST-DILATION | depth_vis | mask | warped

    Reading happens one video at a time and each is immediately resized to
    panel size, so peak memory stays modest even with long 4K inputs.
    """
    from hires_utils import read_video, write_video_ffmpeg

    # Panel size: 4K / (3 cols, 2 rows) = 1280x1080
    PW = 1280
    PH = 1080
    GW = PW * 3  # 3840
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
        # row 1: pre
        grid[t, 0:PH,    0:PW      ] = dv_pre[t]
        grid[t, 0:PH,    PW:2*PW   ] = ma_pre[t]
        grid[t, 0:PH,    2*PW:GW   ] = wa_pre[t]
        # row 2: post
        grid[t, PH:GH,   0:PW      ] = dv_post[t]
        grid[t, PH:GH,   PW:2*PW   ] = ma_post[t]
        grid[t, PH:GH,   2*PW:GW   ] = wa_post[t]

    # Text labels on every frame so they are readable while scrubbing
    font = cv2.FONT_HERSHEY_SIMPLEX
    yellow = (0, 255, 255)  # BGR-ish but we pass RGB to ffmpeg -> user sees yellow-ish
    white = (255, 255, 255)
    for t in range(N):
        # row banners (bottom-left of each row, large)
        cv2.putText(grid[t], "PRE-DILATION",
                    (20, PH - 20), font, 1.6, yellow, 3, cv2.LINE_AA)
        cv2.putText(grid[t], f"POST-DILATION (k={k_eff})",
                    (20, GH - 20), font, 1.6, yellow, 3, cv2.LINE_AA)
        # column headers (top-left of each panel, small)
        cv2.putText(grid[t], "depth_vis", (20, 50),       font, 1.0, white, 2, cv2.LINE_AA)
        cv2.putText(grid[t], "mask",      (PW + 20, 50),  font, 1.0, white, 2, cv2.LINE_AA)
        cv2.putText(grid[t], "warped",    (2*PW + 20, 50), font, 1.0, white, 2, cv2.LINE_AA)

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
    depth_res: int = 1920,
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
    pre_trained_path: str = "./weights/stable-video-diffusion-img2vid-xt-1-1",
    depthcrafter_path: str = "./weights/DepthCrafter",
    skip_existing: bool = True,
):
    input_video = str(input_video)
    save_dir = str(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    stem = Path(input_video).stem
    suffix = build_param_suffix(
        max_disp=max_disp, depth_res=depth_res,
        upscale_method=upscale_method, tile_num=tile_num,
        depth_dilate_size=depth_dilate_size,
        zero_depth=zero_depth, scale_factor=scale_factor,
        full=full_param_names, include_fusion=False,
    )
    paths = stage_paths(save_dir, stem, suffix)

    is_dilation_on = bool(depth_dilate_size) and int(depth_dilate_size) > 0
    want_debug = bool(debug_dilation) and is_dilation_on

    # Figure out what files we need for skip_existing
    required = [paths["warped"], paths["mask"], paths["depthvis"], paths["stage12_meta"]]
    if want_debug:
        required += [
            paths["depthvis_pre"], paths["warped_pre"], paths["mask_pre"],
            paths["dilate_debug_grid"],
        ]
    if skip_existing and all(os.path.exists(p) for p in required):
        print(f"[stage 1-2 SKIP] all Stage 1-2 outputs exist for {stem}")
        return 0

    # Read input 4K
    print(f"[stage 1-2] input: {input_video}")
    from hires_utils import read_video
    rgb_4k, fps = read_video(input_video, process_length)
    N, H, W, _ = rgb_4k.shape
    print(f"[stage 1-2] {N} frames @ {H}x{W} @ {fps:.2f} fps")

    # Stage 1: DepthCrafter + bicubic 4K upsample (NO dilation inside)
    depth_4k, depth_vis_raw_f32, fps_from_dc, n_from_dc = _run_depthcrafter(
        input_video, depthcrafter_path, pre_trained_path,
        depth_res, process_length, H, W,
    )
    # trust DepthCrafter-side n (= actual frames processed)
    if n_from_dc != N:
        print(f"[stage 1-2] frame count adjusted: {N} -> {n_from_dc}")
        rgb_4k = rgb_4k[:n_from_dc]
        N = n_from_dc

    # --- Debug branch: save pre-dilation outputs BEFORE mutating depth_4k ---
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
        write_video_ffmpeg(paths["mask_pre"],
                           np.stack([mask_pre]*3, axis=-1), fps)
        del warped_pre, mask_pre
        gc.collect()

    # --- Dilate in place (if enabled) ---
    k_eff = 0
    if is_dilation_on:
        k_eff = _dilate_depth_inplace(depth_4k, depth_dilate_size)
        print(f"[stage 1.5] depth dilated in place with {k_eff}x{k_eff} kernel")
        # depth changed -> recompute vis for the post-dilation output
        depth_vis_u8 = _depth_to_vis_u8(depth_4k)
    else:
        # No dilation: pre-dilation vis == post-dilation vis, reuse directly
        depth_vis_u8 = np.clip(depth_vis_raw_f32 * 255.0, 0, 255).astype(np.uint8)
    del depth_vis_raw_f32
    gc.collect()

    # --- Stage 2: Final 4K forward warp (post-dilation if dilation was applied) ---
    print(f"[stage 2] 4K splat (max_disp={max_disp}, zero_depth={zero_depth}, scale_factor={scale_factor}){' [post-dilation]' if is_dilation_on else ''}")
    warped_4k, mask_4k = _run_splat_4k(
        rgb_4k, depth_4k, max_disp, splat_batch_size,
        zero_depth=zero_depth, scale_factor=scale_factor,
    )

    # Save standard outputs
    write_video_ffmpeg(paths["warped"], warped_4k, fps)
    write_video_ffmpeg(paths["mask"], np.stack([mask_4k]*3, axis=-1), fps)
    write_video_ffmpeg(paths["depthvis"], depth_vis_u8, fps)
    write_meta(paths["stage12_meta"], H=H, W=W, fps=fps, N=N)

    # Free heavy arrays before composing debug grid (which re-reads from disk)
    del warped_4k, mask_4k, depth_vis_u8, depth_4k, rgb_4k
    gc.collect()

    # --- Debug grid compose (reads 6 mp4s from disk, downsamples, composes) ---
    if want_debug:
        _compose_dilation_debug_grid(paths, fps, k_eff)

    print(f"[stage 1-2 DONE] {stem}")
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
