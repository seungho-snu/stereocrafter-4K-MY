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
    depth_dilate_size: int = 0,
):
    """DepthCrafter at depth_res, then bicubic-upsample depth to 4K.

    If depth_dilate_size > 0, a grayscale max-filter (cv2.dilate on float32)
    of that kernel size is applied per-frame AFTER the 4K upsample and
    min-max normalization, BEFORE visualization. This sharpens foreground
    silhouettes that bicubic upsampling softened, at the cost of a few-pixel
    foreground bleed.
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

    # Optional: grayscale max-filter (dilation) on the 4K depth map.
    # Purpose: bicubic upsample creates soft ramps at object silhouettes,
    # which warp to intermediate positions and cause "smeared" boundary
    # artifacts. Dilating (max filter) assigns those ramp pixels the
    # foreground depth value, so they warp cleanly with the foreground.
    # Typical values for 4K: 5, 7, 9, 11. 0 = off.
    if depth_dilate_size and depth_dilate_size > 0:
        k = int(depth_dilate_size) | 1  # force odd
        kernel = np.ones((k, k), np.uint8)
        for i in range(depth_up.shape[0]):
            depth_up[i] = cv2.dilate(depth_up[i], kernel, iterations=1)
        print(f"[stage1] depth dilated with {k}x{k} kernel (after 4K upsample)")

    vis = vis_sequence_depth(depth_up)  # (N, H, W, 3) float32 [0, 1]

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


def _run_splat_4k(rgb_frames, depth_4k, max_disp, batch_size=4):
    N, H, W, _ = rgb_frames.shape
    warper = _ForwardWarpStereo().cuda()

    warped = np.empty_like(rgb_frames)
    mask = np.zeros((N, H, W), dtype=np.uint8)

    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        ims = torch.from_numpy(rgb_frames[i:j].astype(np.float32) / 255.0) \
                   .permute(0, 3, 1, 2).cuda()
        d = torch.from_numpy(depth_4k[i:j]).unsqueeze(1).float().cuda()
        d = d * 2.0 - 1.0
        d = d * max_disp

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
# Main
# =============================================================================
def main(
    input_video: str,
    save_dir: str = "./outputs_hires_fusion",
    depth_res: int = 1920,
    max_disp: float = 20.0,
    upscale_method: str = "bicubic",
    tile_num: int = 2,
    depth_dilate_size: int = 0,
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
    )
    paths = stage_paths(save_dir, stem, suffix)

    if (skip_existing
            and os.path.exists(paths["warped"])
            and os.path.exists(paths["mask"])
            and os.path.exists(paths["depthvis"])
            and os.path.exists(paths["stage12_meta"])):
        print(f"[stage 1-2 SKIP] all Stage 1-2 outputs exist for {stem}")
        return 0

    # Read input 4K
    print(f"[stage 1-2] input: {input_video}")
    from hires_utils import read_video
    rgb_4k, fps = read_video(input_video, process_length)
    N, H, W, _ = rgb_4k.shape
    print(f"[stage 1-2] {N} frames @ {H}x{W} @ {fps:.2f} fps")

    # Stage 1: DepthCrafter + upsample to 4K
    depth_4k, depth_vis_4k, fps_from_dc, n_from_dc = _run_depthcrafter(
        input_video, depthcrafter_path, pre_trained_path,
        depth_res, process_length, H, W,
        depth_dilate_size=depth_dilate_size,
    )
    # trust DepthCrafter-side n (= actual frames processed)
    if n_from_dc != N:
        print(f"[stage 1-2] frame count adjusted: {N} -> {n_from_dc}")
        rgb_4k = rgb_4k[:n_from_dc]
        N = n_from_dc

    # Stage 2: 4K forward warp
    print(f"[stage 2] 4K splat (max_disp={max_disp})")
    warped_4k, mask_4k = _run_splat_4k(rgb_4k, depth_4k, max_disp, splat_batch_size)

    # Save outputs
    write_video_ffmpeg(paths["warped"], warped_4k, fps)
    write_video_ffmpeg(paths["mask"], np.stack([mask_4k]*3, axis=-1), fps)
    depth_vis_u8 = np.clip(depth_vis_4k * 255.0, 0, 255).astype(np.uint8)
    write_video_ffmpeg(paths["depthvis"], depth_vis_u8, fps)
    write_meta(paths["stage12_meta"], H=H, W=W, fps=fps, N=N)

    print(f"[stage 1-2 DONE] {stem}")
    print(f"  warped:   {paths['warped']}")
    print(f"  mask:     {paths['mask']}")
    print(f"  depthvis: {paths['depthvis']}")
    print(f"  meta:     {paths['stage12_meta']}")
    return 0


if __name__ == "__main__":
    Fire(main)
