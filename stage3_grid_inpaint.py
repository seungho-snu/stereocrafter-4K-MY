"""
Stage 3: Compose 1920 grid from Stage 1-2 outputs + StereoCrafter inpainting.

Runs as an INDEPENDENT process. Reads stage 1-2 artifacts from disk, composes
a 2x2 grid at reduced resolution, then invokes StereoCrafter's
inpainting_inference.py (as ANOTHER subprocess because that's how the upstream
code was designed).

Two independent processes means the CUDA context stays clean:
  - This process: numpy grid compose only. No CUDA.
  - Child process (inpainting_inference.py): StereoCrafter Stage 2 only.
                                              Gets the full GPU to itself.

Inputs:
    --input_video, --save_dir, (suffix determinant params)
    --stereocrafter_path
    --tile_num

Outputs:
    <stem>_stage3_1920_grid<suffix>.mp4
    <stem>_stage3_1920_grid<suffix>_inpainting_results_sbs.mp4
    <stem>_stage3_stderr<suffix>.log  (always written)
"""

from __future__ import annotations
import os
import sys
import subprocess
from pathlib import Path

import numpy as np
import cv2
from fire import Fire

from hires_utils import (
    build_param_suffix, build_param_suffix_v2, stage_paths,
    read_video, write_video_ffmpeg, read_meta,
)


def _compose_grid(
    rgb_4k: np.ndarray,       # (N, H, W, 3) uint8
    depth_vis_4k: np.ndarray, # (N, H, W, 3) uint8
    warped_4k: np.ndarray,    # (N, H, W, 3) uint8
    mask_4k: np.ndarray,      # (N, H, W)    uint8 {0, 255}
    grid_side: int = 1920,
) -> np.ndarray:
    """
    2x2 grid for StereoCrafter Stage 2.

    Quadrant size rounded to 128-multiple so the UNet's 3-level down path
    always halves cleanly (latent = pixel / 8 => must be 16-multiple).
    """
    N, H, W, _ = rgb_4k.shape
    scale = grid_side / max(H, W)
    h = round(H * scale / 128) * 128
    w = round(W * scale / 128) * 128
    h = max(h, 128)
    w = max(w, 128)
    print(f"[stage3] grid quadrant: 4K {H}x{W} -> {h}x{w} (128-multiple)")

    GH, GW = h * 2, w * 2
    grid = np.zeros((N, GH, GW, 3), dtype=np.uint8)
    mask_3ch = np.stack([mask_4k, mask_4k, mask_4k], axis=-1)

    for t in range(N):
        tl = cv2.resize(rgb_4k[t],       (w, h), interpolation=cv2.INTER_AREA)
        tr = cv2.resize(depth_vis_4k[t], (w, h), interpolation=cv2.INTER_AREA)
        bl = cv2.resize(mask_3ch[t],     (w, h), interpolation=cv2.INTER_AREA)
        br = cv2.resize(warped_4k[t],    (w, h), interpolation=cv2.INTER_AREA)
        grid[t, :h,  :w ] = tl
        grid[t, :h,  w: ] = tr
        grid[t, h:,  :w ] = bl
        grid[t, h:,  w: ] = br

    return grid


def _call_stereocrafter_stage2(
    pre_trained_path: str,
    stereocrafter_path: str,
    grid_path: str,
    save_dir: str,
    tile_num: int,
    log_path: str,
):
    """
    Invoke upstream inpainting_inference.py as a subprocess, stream its output
    to the terminal and tee to a log file. Raise with full log on failure.
    """
    cmd = [
        sys.executable, "-u",
        "inpainting_inference.py",
        "--pre_trained_path",  str(pre_trained_path),
        "--unet_path",         str(stereocrafter_path),
        "--input_video_path",  str(grid_path),
        "--save_dir",          str(save_dir),
        "--tile_num",          str(tile_num),
    ]
    print(f"[stage3] $ {' '.join(cmd)}")
    print(f"[stage3]   (stderr also -> {log_path})")

    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"

    with open(log_path, "w") as log_f:
        log_f.write(f"# cmd: {' '.join(cmd)}\n")
        log_f.write(f"# cwd: {os.getcwd()}\n")
        log_f.write(f"# python: {sys.executable}\n\n")
        log_f.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
            env=child_env,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_f.write(line)
            log_f.flush()
        rc = proc.wait()

    if rc != 0:
        with open(log_path) as f:
            log_lines = f.readlines()
        tail = "".join(log_lines[-60:])
        raise RuntimeError(
            f"StereoCrafter Stage 2 failed (rc={rc}).\n"
            f"--- last 60 lines from {log_path} ---\n"
            f"{tail}\n"
            f"--- end of log ---"
        )


def main(
    input_video: str,
    save_dir: str = "./outputs_hires_fusion",
    depth_res: int = 1920,
    max_disp: float = 20.0,
    zero_depth: float = 0.5,
    scale_factor: float = 2.0,
    upscale_method: str = "bicubic",
    tile_num: int = 2,
    depth_dilate_size: int = 0,
    full_param_names: bool = False,
    pre_trained_path: str = "./weights/stable-video-diffusion-img2vid-xt-1-1",
    stereocrafter_path: str = "./weights/StereoCrafter",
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

    # Check that Stage 1-2 ran
    needed = ["warped", "mask", "depthvis", "stage12_meta"]
    missing = [p for p in needed if not os.path.exists(paths[p])]
    if missing:
        raise FileNotFoundError(
            f"Stage 3 needs Stage 1-2 outputs. Missing: {[paths[p] for p in missing]}\n"
            f"Run stage12_depth_splat.py first."
        )

    # Skip everything if final stage 3 output exists
    if skip_existing and os.path.exists(paths["inpaint_sbs"]):
        print(f"[stage 3 SKIP] exists: {paths['inpaint_sbs']}")
        return 0

    # Load Stage 1-2 artifacts
    meta = read_meta(paths["stage12_meta"])
    print(f"[stage 3] loaded meta: H={meta['H']}, W={meta['W']}, N={meta['N']}, fps={meta['fps']}")

    # Read input video (for grid quadrant TL: left RGB)
    rgb_4k, fps = read_video(input_video, meta["N"])
    if rgb_4k.shape[0] > meta["N"]:
        rgb_4k = rgb_4k[:meta["N"]]

    warped_4k, _ = read_video(paths["warped"])
    mask_rgb, _  = read_video(paths["mask"])
    depth_vis,_  = read_video(paths["depthvis"])

    # Mask stored as 3-channel; take any one channel
    mask_4k = mask_rgb[..., 0]
    # Force binary {0, 255}
    mask_4k = (mask_4k > 127).astype(np.uint8) * 255

    # Compose grid
    if skip_existing and os.path.exists(paths["grid"]):
        print(f"[stage 3] grid exists, reusing: {paths['grid']}")
    else:
        grid = _compose_grid(rgb_4k, depth_vis, warped_4k, mask_4k, 1920)
        write_video_ffmpeg(paths["grid"], grid, meta["fps"])
        print(f"[stage 3] grid written: {paths['grid']}")
        del grid

    # Free as much memory as possible (big numpy arrays)
    del rgb_4k, warped_4k, mask_rgb, mask_4k, depth_vis
    import gc
    gc.collect()

    # Call StereoCrafter Stage 2 subprocess
    _call_stereocrafter_stage2(
        pre_trained_path=pre_trained_path,
        stereocrafter_path=stereocrafter_path,
        grid_path=paths["grid"],
        save_dir=save_dir,
        tile_num=tile_num,
        log_path=paths["stage3_log"],
    )

    if not os.path.exists(paths["inpaint_sbs"]):
        raise RuntimeError(
            f"StereoCrafter Stage 2 returned rc=0 but expected output is missing: "
            f"{paths['inpaint_sbs']}. Check the log: {paths['stage3_log']}"
        )

    print(f"[stage 3 DONE] {stem}")
    print(f"  grid:          {paths['grid']}")
    print(f"  inpainted sbs: {paths['inpaint_sbs']}")
    return 0


if __name__ == "__main__":
    Fire(main)
