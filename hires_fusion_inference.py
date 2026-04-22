"""
Hi-res fusion pipeline for StereoCrafter.

4K input video -> 4K right-eye video with hole-fill from 1920 diffusion, then
half-width 3840x2160 SBS.

Pipeline
========
    stage 1  DepthCrafter at depth_res (default 1920 long-side)
             -> temporal-consistent depth
             -> bicubic upsample to 4K

    stage 2  4K forward warp (horizontal disparity)
             -> 4K warped right view (sharp, has holes)
             -> 4K occlusion mask

    stage 3  Compose 2x2 grid at 1920 for StereoCrafter Stage 2:
                 top-left     = left RGB (downsampled)
                 top-right    = depth vis (downsampled)
                 bottom-left  = occlusion mask (downsampled)
                 bottom-right = warped right (downsampled)
             Run inpainting_inference.py on this grid.
             -> 1920 inpainted right view (no holes, smooth)

    stage 4  Upsample 1920 inpaint to 4K (bicubic default)

    stage 5  Alpha-feather fusion:
                 fused_4k = soft_mask * inpaint_4k + (1 - soft_mask) * warped_4k

    stage 6  Half-width SBS compose:
                 left  4K 3840x2160  ->  1920x2160   (cv2.resize bicubic)
                 right 4K 3840x2160  ->  1920x2160
                 SBS 3840x2160 = concat( left_half, right_half )


Each stage writes an intermediate mp4 into save_dir with skip_existing support,
so individual stages can be re-run selectively.
"""

from __future__ import annotations
import os
import sys
import gc
import shutil
import subprocess
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from fire import Fire
from decord import VideoReader, cpu

# Local modules
from fusion import fuse_video


# =============================================================================
# Video I/O helpers
# =============================================================================
def read_video(path: str, process_length: int = -1) -> tuple[np.ndarray, float]:
    """Read entire video to (N, H, W, 3) uint8 RGB and return fps."""
    vr = VideoReader(path, ctx=cpu(0))
    fps = vr.get_avg_fps()
    n = len(vr) if process_length < 0 else min(process_length, len(vr))
    frames = vr.get_batch(list(range(n))).asnumpy()  # (N, H, W, 3) uint8 RGB
    return frames, fps


def write_video_ffmpeg(path: str, frames: np.ndarray, fps: float, crf: int = 16) -> None:
    """
    Write (N, H, W, 3) uint8 RGB to disk using libx264 yuv420p via ffmpeg pipe.

    Avoids OpenCV's mp4v, which produces decord-incompatible files at 4K
    (see cuda/linux-dev-notes ffmpeg/decord-호환성.md).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    N, H, W, _ = frames.shape

    if shutil.which("ffmpeg") is None:
        # Fallback: OpenCV mp4v (risky at 4K but at least produces *something*)
        print(f"[write_video] ffmpeg not found, falling back to cv2 mp4v")
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for f in frames:
            out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        out.release()
        return

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-an", path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc} for {path}")


# =============================================================================
# Stage 1: DepthCrafter at reduced resolution
# =============================================================================
def run_depthcrafter(
    input_video: str,
    depthcrafter_path: str,
    pre_trained_path: str,
    depth_res: int,
    process_length: int,
    target_h: int,
    target_w: int,
):
    """
    Run DepthCrafter at depth_res, then bicubic-upsample depth to (target_h, target_w).

    Returns
    -------
    depth_up : np.ndarray (N, target_h, target_w) float32 in [0, 1]
    depth_vis : np.ndarray (N, target_h, target_w, 3) float32 in [0, 1]  for grid compose
    fps : float
    """
    # Lazy imports so that fusion.py self-test doesn't need DepthCrafter installed
    from dependency.DepthCrafter.depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
    from dependency.DepthCrafter.depthcrafter.unet import (
        DiffusersUNetSpatioTemporalConditionModelDepthCrafter,
    )
    from dependency.DepthCrafter.depthcrafter.utils import vis_sequence_depth
    from diffusers.training_utils import set_seed

    # Frame reader at depth_res
    vid = VideoReader(input_video, ctx=cpu(0))
    oh, ow = vid.get_batch([0]).shape[1:3]
    fps = vid.get_avg_fps()
    # Round to 64-multiple as DepthCrafter expects
    scale = depth_res / max(oh, ow)
    h = round(oh * scale / 64) * 64
    w = round(ow * scale / 64) * 64
    vid2 = VideoReader(input_video, ctx=cpu(0), width=w, height=h)
    n = len(vid2) if process_length < 0 else min(process_length, len(vid2))
    frames = vid2.get_batch(list(range(n))).asnumpy().astype("float32") / 255.0

    print(f"[stage1 DepthCrafter] original {oh}x{ow} -> depth_res {h}x{w}, frames={n}")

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

    # (N, H, W, 3) -> (N, H, W)
    depth_low = res.sum(-1) / res.shape[-1]

    # Upsample to 4K (target_h, target_w)
    t = torch.from_numpy(depth_low).unsqueeze(1).float().contiguous().cuda()  # (N,1,h,w)
    t_up = F.interpolate(t, size=(target_h, target_w), mode="bicubic", align_corners=False)
    depth_up = t_up.cpu().numpy()[:, 0]  # (N, target_h, target_w)

    # Normalize across whole video
    depth_up = (depth_up - depth_up.min()) / (depth_up.max() - depth_up.min() + 1e-8)
    vis = vis_sequence_depth(depth_up)  # (N, H, W, 3) float32 in [0, 1]

    # Cleanup
    del pipe, unet, t, t_up
    torch.cuda.empty_cache()
    gc.collect()
    return depth_up, vis, fps


# =============================================================================
# Stage 2: 4K forward warp
# =============================================================================
class _ForwardWarpStereo(torch.nn.Module):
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
        weights = (1.414) ** weights  # numerical-safe exp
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


def run_splat_4k(
    rgb_frames: np.ndarray,   # (N, H, W, 3) uint8
    depth_4k: np.ndarray,     # (N, H, W)    float32 [0, 1]
    max_disp: float,
    batch_size: int = 4,
):
    """
    4K forward warp for the right eye.

    Returns
    -------
    warped : (N, H, W, 3) uint8    warped right view with holes
    mask   : (N, H, W)    uint8 {0,255}   1 (255) where hole
    """
    N, H, W, _ = rgb_frames.shape
    warper = _ForwardWarpStereo().cuda()

    warped = np.empty_like(rgb_frames)
    mask = np.zeros((N, H, W), dtype=np.uint8)

    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        ims = torch.from_numpy(rgb_frames[i:j].astype(np.float32) / 255.0) \
                   .permute(0, 3, 1, 2).cuda()             # (B, 3, H, W)
        d = torch.from_numpy(depth_4k[i:j]).unsqueeze(1).float().cuda()  # (B, 1, H, W)
        d = d * 2.0 - 1.0
        d = d * max_disp

        with torch.no_grad():
            w_ims, occ = warper(ims, d)  # w_ims (B,3,H,W) in [0,1], occ (B,1,H,W) {0..1}

        w_np = (w_ims.clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
        m_np = (occ.squeeze(1).cpu().numpy() > 0.5).astype(np.uint8) * 255

        warped[i:j] = w_np
        mask[i:j] = m_np

        del ims, d, w_ims, occ
        torch.cuda.empty_cache()
        gc.collect()

    return warped, mask


# =============================================================================
# Stage 3: Compose grid for StereoCrafter Stage 2
# =============================================================================
def compose_stage2_grid(
    rgb_4k: np.ndarray,       # (N, H, W, 3) uint8
    depth_vis_4k: np.ndarray, # (N, H, W, 3) float32 [0, 1]
    warped_4k: np.ndarray,    # (N, H, W, 3) uint8
    mask_4k: np.ndarray,      # (N, H, W)    uint8 {0, 255}
    grid_side: int = 1920,
) -> np.ndarray:
    """
    Build the 2x2 grid StereoCrafter Stage 2 expects, at a reduced resolution
    so that its UNet doesn't OOM/SDPA-fail.

    grid layout (each quadrant is grid_side wide = 1920, and grid_side * H/W tall):
        +----------------+----------------+
        |  left RGB      |  depth vis     |
        +----------------+----------------+
        |  occlusion     |  warped right  |
        +----------------+----------------+

    Each quadrant downsampled so that max(h, w) = grid_side and sides are
    multiples of 64 (StereoCrafter requirement).
    """
    N, H, W, _ = rgb_4k.shape
    # Scale so that max side = grid_side, keep aspect.
    # IMPORTANT: round to a 128-multiple (not 64) because StereoCrafter Stage 2
    # UNet does 3-level spatial downsampling on the latent, and the VAE already
    # downsamples by 8x. So a pixel-level 64-multiple gives latent with 8x
    # factor which then needs to survive 3 more /2 steps (= 8x). 64 / 8 = 8
    # satisfies the first two down steps but fails the third if the latent
    # dimension is odd after two halvings (e.g. 136 -> 68 -> 34 -> 17, fails).
    # 128-multiple => latent = 16-multiple => survives 3 halvings (16/8=2).
    scale = grid_side / max(H, W)
    h = round(H * scale / 128) * 128
    w = round(W * scale / 128) * 128
    # Guard against rounding to 0 on very small inputs
    h = max(h, 128)
    w = max(w, 128)
    print(f"[stage3 grid] 4K {H}x{W} -> quadrant {h}x{w} (128-multiple, safe for 3-level UNet)")

    GH, GW = h * 2, w * 2
    grid_frames = np.zeros((N, GH, GW, 3), dtype=np.uint8)

    mask_3ch = np.stack([mask_4k, mask_4k, mask_4k], axis=-1)  # (N, H, W, 3)
    depth_vis_u8 = np.clip(depth_vis_4k * 255.0, 0, 255).astype(np.uint8)

    for t in range(N):
        tl = cv2.resize(rgb_4k[t],       (w, h), interpolation=cv2.INTER_AREA)
        tr = cv2.resize(depth_vis_u8[t], (w, h), interpolation=cv2.INTER_AREA)
        bl = cv2.resize(mask_3ch[t],     (w, h), interpolation=cv2.INTER_AREA)
        br = cv2.resize(warped_4k[t],    (w, h), interpolation=cv2.INTER_AREA)
        grid_frames[t, :h,  :w ] = tl
        grid_frames[t, :h,  w: ] = tr
        grid_frames[t, h:,  :w ] = bl
        grid_frames[t, h:,  w: ] = br

    return grid_frames


# =============================================================================
# Stage 4: Upsample Stage-2 result to 4K
# =============================================================================
INTERP_MAP = {
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
    "bilinear": cv2.INTER_LINEAR,
}


def extract_right_from_stage2_sbs(
    sbs_video: np.ndarray,  # (N, H, 2*w, 3) uint8  -- StereoCrafter output SBS
) -> np.ndarray:
    """Take the right half of each SBS frame (that's the inpainted right view)."""
    N, H, W2, _ = sbs_video.shape
    W = W2 // 2
    return sbs_video[:, :, W:, :].copy()


def upsample_video_4k(
    low_video: np.ndarray,   # (N, h, w, 3) uint8
    target_h: int, target_w: int,
    method: str = "bicubic",
) -> np.ndarray:
    """Per-frame cv2.resize to 4K."""
    interp = INTERP_MAP[method]
    N = low_video.shape[0]
    out = np.empty((N, target_h, target_w, 3), dtype=np.uint8)
    for t in range(N):
        out[t] = cv2.resize(low_video[t], (target_w, target_h), interpolation=interp)
    return out


# =============================================================================
# Stage 6: Half-width SBS
# =============================================================================
def compose_halfwidth_sbs(
    left_4k: np.ndarray,   # (N, H, W, 3) uint8
    right_4k: np.ndarray,  # (N, H, W, 3) uint8
) -> np.ndarray:
    """
    Half-width SBS: each 4K view downsampled horizontally to W/2, then concat.
    Output shape: (N, H, W, 3) -- same as a single 4K view.
    """
    assert left_4k.shape == right_4k.shape
    N, H, W, _ = left_4k.shape
    W_half = W // 2

    out = np.empty((N, H, W, 3), dtype=np.uint8)
    for t in range(N):
        l_half = cv2.resize(left_4k[t],  (W_half, H), interpolation=cv2.INTER_CUBIC)
        r_half = cv2.resize(right_4k[t], (W_half, H), interpolation=cv2.INTER_CUBIC)
        out[t, :, :W_half]     = l_half
        out[t, :, W_half:W]    = r_half
    return out


# =============================================================================
# Main orchestrator
# =============================================================================
def main(
    input_video: str,
    save_dir: str = "./outputs_hires_fusion",
    # depth / splat
    depth_res: int = 1920,
    max_disp: float = 20.0,
    # diffusion
    tile_num: int = 2,
    # fusion
    upscale_method: str = "bicubic",
    dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    # model paths
    pre_trained_path: str = "./weights/stable-video-diffusion-img2vid-xt-1-1",
    depthcrafter_path: str = "./weights/DepthCrafter",
    stereocrafter_path: str = "./weights/StereoCrafter",
    # misc
    process_length: int = -1,
    splat_batch_size: int = 4,
    skip_existing: bool = True,
):
    """
    4K video -> half-width SBS 3840x2160 via hi-res fusion.

    Parameters
    ----------
    input_video : path to a 4K (or near-4K) video file.
    save_dir : where intermediate and final mp4s go.
    depth_res : long-side resolution for DepthCrafter. 1920 recommended,
                1280/1024 for safer memory footprint.
    max_disp : disparity scale for the right eye.
    tile_num : StereoCrafter Stage 2 tile count. 2 is the validated value.
    upscale_method : bicubic or lanczos (for 1920 inpaint -> 4K).
    dilate_size, blur_ksize, blur_sigma : alpha-feather params.
    skip_existing : if True, reuse any stage output that already exists.
    """
    input_video = str(input_video)
    save_dir = str(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    stem = Path(input_video).stem
    # Encode non-default params in filenames so sweeps don't clobber prior runs.
    suf_bits = []
    if max_disp != 20.0:         suf_bits.append(f"md{int(max_disp)}")
    if depth_res != 1920:        suf_bits.append(f"dr{depth_res}")
    if upscale_method != "bicubic": suf_bits.append(f"up{upscale_method[:3]}")
    suffix = ("_" + "_".join(suf_bits)) if suf_bits else ""

    # Intermediate paths
    p_warp   = f"{save_dir}/{stem}_stage2_4k_warped{suffix}.mp4"
    p_mask   = f"{save_dir}/{stem}_stage2_4k_mask{suffix}.mp4"
    p_grid   = f"{save_dir}/{stem}_stage3_1920_grid{suffix}.mp4"
    p_sbs_lo = f"{save_dir}/{stem}_stage3_1920_grid{suffix}_inpainting_results_sbs.mp4"
    p_fused  = f"{save_dir}/{stem}_stage5_4k_fused_right{suffix}.mp4"
    p_final  = f"{save_dir}/{stem}_final_sbs_halfwidth{suffix}.mp4"

    # ---- Read 4K input ----
    print(f"[input] {input_video}")
    rgb_4k, fps = read_video(input_video, process_length)
    N, H, W, _ = rgb_4k.shape
    print(f"[input] {N} frames at {H}x{W} @ {fps:.2f} fps")

    # ---- Stages 1-2: DepthCrafter + 4K splat ----
    if skip_existing and os.path.exists(p_warp) and os.path.exists(p_mask):
        print(f"[stage 1-2 SKIP] reusing {p_warp} and {p_mask}")
        warped_4k, _ = read_video(p_warp)
        mask_frames_rgb, _ = read_video(p_mask)
        # mask is stored as BGR triplicate; take any channel
        mask_4k = mask_frames_rgb[..., 0]
        # Also need depth_vis for the grid -- rebuild quickly
        # (read_video reads RGB, so depth_vis can be recovered from mask folder?
        #  but we didn't save it. Cheap re-compute: read depth again -> but that
        #  requires the depth itself. Easiest: re-run Stage 1 lightly.)
        # To keep skip path simple, require Stage 3 to exist together.
        if not (skip_existing and os.path.exists(p_grid)):
            print("[stage 1-2 SKIP] but grid missing; will need depth_vis. Re-running Stage 1.")
            depth_4k, depth_vis_4k, _ = run_depthcrafter(
                input_video, depthcrafter_path, pre_trained_path,
                depth_res, process_length, H, W,
            )
        else:
            depth_vis_4k = None  # grid exists already, not needed
    else:
        depth_4k, depth_vis_4k, _ = run_depthcrafter(
            input_video, depthcrafter_path, pre_trained_path,
            depth_res, process_length, H, W,
        )
        print(f"[stage 2] forward warp @4K (max_disp={max_disp})")
        warped_4k, mask_4k = run_splat_4k(rgb_4k, depth_4k, max_disp, splat_batch_size)
        write_video_ffmpeg(p_warp, warped_4k, fps)
        # Save mask as 3-channel video
        mask_rgb = np.stack([mask_4k, mask_4k, mask_4k], axis=-1)
        write_video_ffmpeg(p_mask, mask_rgb, fps)
        del depth_4k

    # ---- Stage 3: Compose 1920 grid, call StereoCrafter Stage 2 ----
    if skip_existing and os.path.exists(p_sbs_lo):
        print(f"[stage 3 SKIP] reusing {p_sbs_lo}")
        inpaint_sbs_lo, _ = read_video(p_sbs_lo)
    else:
        if depth_vis_4k is None:
            # Was skipped above. Rebuild depth_vis from stage1 now.
            print("[stage 3] depth_vis missing; re-running Stage 1 for visualization")
            _, depth_vis_4k, _ = run_depthcrafter(
                input_video, depthcrafter_path, pre_trained_path,
                depth_res, process_length, H, W,
            )
        grid_frames = compose_stage2_grid(rgb_4k, depth_vis_4k, warped_4k, mask_4k, 1920)
        write_video_ffmpeg(p_grid, grid_frames, fps)
        del grid_frames, depth_vis_4k

        # Free as much GPU memory as possible before the Stage 2 subprocess.
        # The subprocess loads SVD UNet + VAE + image encoder and can need
        # 30+ GB; any residue from DepthCrafter / Forward_Warp held by *this*
        # process will starve it even though it's a separate Python process
        # (not quite — CUDA contexts are per-process, but Python sometimes
        # retains references that delay the free. Explicit cleanup is safest.)
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()

        # Call StereoCrafter Stage 2 as a subprocess (inpainting_inference.py).
        #
        # Subprocess debugging note:
        # We've seen cases where the child crashes but its stderr does not
        # make it back to the parent terminal before the parent's next print
        # overwrites it (buffering differences on certain hosts — e.g. the
        # supercomputer's Exceed TurboX xterm). To guarantee we can see the
        # real error, we capture stderr to a log file AND stream it live.
        print("[stage 3] calling StereoCrafter inpainting_inference.py ...")
        log_path = os.path.join(save_dir, "stage3_stderr.log")

        # Use the SAME python interpreter as the parent. Critical on uv-managed
        # .venv environments where PATH inheritance is subtle; sys.executable
        # gives the absolute path to the venv's python.
        cmd = [
            sys.executable, "-u",             # unbuffered so output streams live
            "inpainting_inference.py",
            "--pre_trained_path",  str(pre_trained_path),
            "--unet_path",         str(stereocrafter_path),
            "--input_video_path",  str(p_grid),
            "--save_dir",          str(save_dir),
            "--tile_num",          str(tile_num),
        ]
        print(f"[stage 3] $ {' '.join(cmd)}")
        print(f"[stage 3]   (full stderr also being written to {log_path})")

        # Force the child to inherit the parent's env explicitly. This should
        # be the default, but being explicit rules out weird uv/venv behavior.
        # Also force PYTHONUNBUFFERED=1 for belt-and-suspenders.
        child_env = os.environ.copy()
        child_env["PYTHONUNBUFFERED"] = "1"

        # We use Popen so we can tee stderr to a log file while also streaming
        # the child's output live to the parent's terminal.
        with open(log_path, "w") as log_f:
            log_f.write(f"# cmd: {' '.join(cmd)}\n")
            log_f.write(f"# pwd: {os.getcwd()}\n")
            log_f.write(f"# python: {sys.executable}\n")
            log_f.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,   # merge stderr into stdout
                bufsize=1,                   # line-buffered
                text=True,
                env=child_env,
            )
            # Stream output live and tee to log file
            for line in proc.stdout:
                print(line, end="", flush=True)
                log_f.write(line)
                log_f.flush()
            rc = proc.wait()

        if rc != 0:
            # Read back the last ~60 lines from the log so we can print them
            # prominently, since the parent terminal may have scrolled them away.
            with open(log_path) as f:
                log_lines = f.readlines()
            tail = "".join(log_lines[-60:])
            raise RuntimeError(
                f"StereoCrafter Stage 2 failed (rc={rc}).\n"
                f"--- last 60 lines from {log_path} ---\n"
                f"{tail}\n"
                f"--- end of stderr log ---\n"
                f"Full log: {log_path}\n"
                f"Manual reproduction:\n"
                f"  python inpainting_inference.py \\\n"
                f"      --pre_trained_path {pre_trained_path} \\\n"
                f"      --unet_path {stereocrafter_path} \\\n"
                f"      --input_video_path {p_grid} \\\n"
                f"      --save_dir {save_dir} \\\n"
                f"      --tile_num {tile_num}"
            )
        inpaint_sbs_lo, _ = read_video(p_sbs_lo)

    # Right half of SBS = inpainted right view at 1920 grid scale
    inpaint_right_lo = extract_right_from_stage2_sbs(inpaint_sbs_lo)
    print(f"[stage 3] inpaint_right_lo: {inpaint_right_lo.shape}")

    # ---- Stage 4: Upsample to 4K ----
    print(f"[stage 4] upsample 1920 -> 4K ({upscale_method})")
    inpaint_right_4k = upsample_video_4k(inpaint_right_lo, H, W, method=upscale_method)

    # ---- Stage 5: Alpha-feather fusion ----
    if skip_existing and os.path.exists(p_fused):
        print(f"[stage 5 SKIP] reusing {p_fused}")
        fused_4k, _ = read_video(p_fused)
    else:
        print(f"[stage 5] feather fusion "
              f"(dilate={dilate_size}, blur={blur_ksize}, sigma={blur_sigma})")
        fused_4k = fuse_video(
            warped_4k, inpaint_right_4k, mask_4k,
            dilate_size=dilate_size,
            blur_ksize=blur_ksize,
            blur_sigma=blur_sigma,
        )
        write_video_ffmpeg(p_fused, fused_4k, fps)

    # ---- Stage 6: Half-width SBS ----
    print("[stage 6] half-width SBS compose")
    sbs = compose_halfwidth_sbs(rgb_4k, fused_4k)  # (N, H, W, 3)
    write_video_ffmpeg(p_final, sbs, fps)

    print(f"\n[done] final SBS: {p_final}")
    return 0


if __name__ == "__main__":
    Fire(main)
