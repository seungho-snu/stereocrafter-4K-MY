"""
batch_inference.py - StereoCrafter batch processor (Option 2: load models once)

Runs the full 2-stage pipeline (DepthCrafter splatting + StereoCrafter inpainting)
on a single video or every video in a folder, loading each heavy model exactly
once and reusing it across all inputs.

Usage:
    python batch_inference.py \\
        --input_path ./source_video \\
        --save_dir ./outputs \\
        --tile_num 2

    # Single file
    python batch_inference.py \\
        --input_path ./source_video/camel.mp4 \\
        --save_dir ./outputs \\
        --tile_num 2

    # Override weight paths
    python batch_inference.py \\
        --input_path ./source_video \\
        --pre_trained_path ./weights/stable-video-diffusion-img2vid-xt-1-1 \\
        --depthcrafter_path ./weights/DepthCrafter \\
        --stereocrafter_path ./weights/StereoCrafter

Notes:
    - Stage 1 (depth splatting) writes <name>_splatting_results.mp4 to save_dir.
    - Stage 2 (inpainting) writes <name>_inpainting_results_sbs.mp4 and
      <name>_inpainting_results_anaglyph.mp4 to save_dir.
    - If a final *_inpainting_results_sbs.mp4 already exists for a given input,
      that video is skipped. Delete the file to force reprocessing.
    - Intermediate splatting results are also reused if present.
"""
import gc
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from decord import VideoReader, cpu
from fire import Fire

# ---- Stage 1 deps (from depth_splatting_inference.py) ----
from depth_splatting_inference import (
    DepthCrafterDemo,
    ForwardWarpStereo,  # noqa: F401  (kept for reference / possible direct use)
    DepthSplatting,
)

# ---- Stage 2 deps (from inpainting_inference.py) ----
from transformers import CLIPVisionModelWithProjection
from diffusers import AutoencoderKLTemporalDecoder, UNetSpatioTemporalConditionModel

from pipelines.stereo_video_inpainting import (
    StableVideoDiffusionInpaintingPipeline,
    tensor2vid,
)
from inpainting_inference import spatial_tiled_process, write_video_opencv


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Defaults — kept in sync with batch_run.sh and the underlying scripts
DEFAULT_TILE_NUM = 2
DEFAULT_MAX_DISP = 20.0


def build_param_suffix(tile_num: int, max_disp: float) -> str:
    """
    Encode non-default parameters into a filename suffix so different
    runs don't overwrite each other.

    Examples:
        tile_num=2, max_disp=20.0  -> ""                (defaults, clean name)
        tile_num=2, max_disp=30.0  -> "_md30"
        tile_num=3, max_disp=20.0  -> "_tn3"
        tile_num=4, max_disp=30.0  -> "_md30_tn4"
        tile_num=2, max_disp=22.5  -> "_md22.5"
    """
    parts = []
    if float(max_disp) != float(DEFAULT_MAX_DISP):
        md = float(max_disp)
        md_str = f"{int(md)}" if md == int(md) else f"{md:g}"
        parts.append(f"md{md_str}")
    if int(tile_num) != int(DEFAULT_TILE_NUM):
        parts.append(f"tn{int(tile_num)}")
    return ("_" + "_".join(parts)) if parts else ""


# =============================================================================
# I/O helpers
# =============================================================================
def collect_videos(input_path: str):
    p = Path(input_path)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        vids = [
            str(f) for f in sorted(p.iterdir())
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS
        ]
        return vids
    raise ValueError(f"'{input_path}' is neither a file nor a directory.")


# =============================================================================
# Stage 1 runner (reuses existing DepthCrafterDemo + DepthSplatting)
# =============================================================================
def run_stage1_splatting(
    depthcrafter_demo: DepthCrafterDemo,
    input_video_path: str,
    output_video_path: str,
    max_disp: float = 20.0,
    process_length: int = -1,
    batch_size: int = 10,
):
    """Produces the 2x2 grid video expected by Stage 2."""
    video_depth, depth_vis = depthcrafter_demo.infer(
        input_video_path,
        output_video_path,
        process_length,
    )
    DepthSplatting(
        input_video_path,
        output_video_path,
        video_depth,
        depth_vis,
        max_disp,
        process_length,
        batch_size,
    )
    # free transient tensors from Stage 1
    del video_depth, depth_vis
    gc.collect()
    torch.cuda.empty_cache()


# =============================================================================
# Stage 2 runner (inpainting with a pre-loaded pipeline)
# =============================================================================
def load_inpainting_pipeline(pre_trained_path: str, stereocrafter_unet_path: str):
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        pre_trained_path,
        subfolder="image_encoder",
        variant="fp16",
        torch_dtype=torch.float16,
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        pre_trained_path,
        subfolder="vae",
        variant="fp16",
        torch_dtype=torch.float16,
    )
    unet = UNetSpatioTemporalConditionModel.from_pretrained(
        stereocrafter_unet_path,
        subfolder="unet_diffusers",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
    )
    image_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    pipeline = StableVideoDiffusionInpaintingPipeline.from_pretrained(
        pre_trained_path,
        image_encoder=image_encoder,
        vae=vae,
        unet=unet,
        torch_dtype=torch.float16,
    )
    pipeline = pipeline.to("cuda")
    return pipeline


def run_stage2_inpainting(
    pipeline: "StableVideoDiffusionInpaintingPipeline",
    input_video_path: str,
    save_dir: str,
    frames_chunk: int = 23,
    overlap: int = 3,
    tile_num: int = 1,
):
    """
    Mirrors the body of inpainting_inference.main() but uses a pre-loaded
    pipeline so multiple videos can be processed without reloading weights.
    """
    os.makedirs(save_dir, exist_ok=True)
    video_name = (
        Path(input_video_path).stem
        .replace("_splatting_results", "")
        + "_inpainting_results"
    )

    video_reader = VideoReader(input_video_path, ctx=cpu(0))
    fps = video_reader.get_avg_fps()
    frame_indices = list(range(len(video_reader)))
    frames = video_reader.get_batch(frame_indices)
    num_frames = len(video_reader)

    # [t,h,w,c] -> [t,c,h,w]
    frames = torch.tensor(frames.asnumpy()).permute(0, 3, 1, 2).float()

    # Split the 2x2 grid produced by Stage 1:
    #   top-left     = original left view
    #   top-right    = depth visualization (unused here)
    #   bottom-left  = occlusion mask
    #   bottom-right = warped right view
    height, width = frames.shape[2] // 2, frames.shape[3] // 2
    frames_left = frames[:, :, :height, :width]
    frames_mask = frames[:, :, height:, :width]
    frames_warpped = frames[:, :, height:, width:]
    frames = torch.cat([frames_warpped, frames_left, frames_mask], dim=0)

    # Force 128-multiple dimensions
    height = height // 128 * 128
    width = width // 128 * 128
    frames = frames[:, :, 0:height, 0:width]

    frames = frames / 255.0
    frames_warpped, frames_left, frames_mask = torch.chunk(frames, chunks=3, dim=0)
    frames_mask = frames_mask.mean(dim=1, keepdim=True)

    results = []
    generated = None
    for i in range(0, num_frames, frames_chunk - overlap):
        if i + overlap >= frames_warpped.shape[0]:
            break

        if generated is not None and i + frames_chunk > frames_warpped.shape[0]:
            cur_i = max(frames_warpped.shape[0] + overlap - frames_chunk, 0)
            cur_overlap = i - cur_i + overlap
        else:
            cur_i = i
            cur_overlap = overlap

        input_frames_i = frames_warpped[cur_i : cur_i + frames_chunk].clone()
        mask_frames_i = frames_mask[cur_i : cur_i + frames_chunk]

        if generated is not None:
            try:
                input_frames_i[:cur_overlap] = generated[-cur_overlap:]
            except Exception as e:
                print(e)
                print(
                    f"i: {i}, cur_i: {cur_i}, cur_overlap: {cur_overlap}, "
                    f"input_frames_i: {input_frames_i.shape}, generated: {generated.shape}"
                )

        video_latents = spatial_tiled_process(
            input_frames_i,
            mask_frames_i,
            pipeline,
            tile_num,
            spatial_n_compress=8,
            min_guidance_scale=1.01,
            max_guidance_scale=1.01,
            decode_chunk_size=8,
            fps=7,
            motion_bucket_id=127,
            noise_aug_strength=0.0,
            num_inference_steps=8,
        )

        video_latents = video_latents.unsqueeze(0)
        if video_latents == torch.float16:
            pipeline.vae.to(dtype=torch.float16)

        video_frames = pipeline.decode_latents(
            video_latents,
            num_frames=video_latents.shape[1],
            decode_chunk_size=2,
        )
        video_frames = tensor2vid(video_frames, pipeline.image_processor, output_type="pil")[0]

        for j in range(len(video_frames)):
            img = video_frames[j]
            video_frames[j] = (
                torch.tensor(np.array(img)).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
            )
        generated = torch.stack(video_frames)
        if i != 0:
            generated = generated[cur_overlap:]
        results.append(generated)

    frames_output = torch.cat(results, dim=0).cpu()

    # SBS output
    frames_sbs = torch.cat([frames_left, frames_output], dim=3)
    frames_sbs_path = os.path.join(save_dir, f"{video_name}_sbs.mp4")
    frames_sbs = (frames_sbs * 255).permute(0, 2, 3, 1).to(dtype=torch.uint8).cpu().numpy()
    write_video_opencv(frames_sbs, fps, frames_sbs_path)

    # Anaglyph (red-cyan) output
    vid_left = (frames_left * 255).permute(0, 2, 3, 1).to(dtype=torch.uint8).cpu().numpy()
    vid_right = (frames_output * 255).permute(0, 2, 3, 1).to(dtype=torch.uint8).cpu().numpy()
    vid_left[:, :, :, 1] = 0
    vid_left[:, :, :, 2] = 0
    vid_right[:, :, :, 0] = 0
    vid_anaglyph = vid_left + vid_right
    vid_anaglyph_path = os.path.join(save_dir, f"{video_name}_anaglyph.mp4")
    write_video_opencv(vid_anaglyph, fps, vid_anaglyph_path)

    # Cleanup
    del frames, frames_left, frames_mask, frames_warpped, results, frames_output
    gc.collect()
    torch.cuda.empty_cache()

    return frames_sbs_path


# =============================================================================
# Driver
# =============================================================================
def main(
    input_path: str,
    save_dir: str = "./outputs",
    pre_trained_path: str = "./weights/stable-video-diffusion-img2vid-xt-1-1",
    depthcrafter_path: str = "./weights/DepthCrafter",
    stereocrafter_path: str = "./weights/StereoCrafter",
    tile_num: int = 2,
    frames_chunk: int = 23,
    overlap: int = 3,
    max_disp: float = 20.0,
    process_length: int = -1,
    splatting_batch_size: int = 10,
    skip_existing: bool = True,
):
    os.makedirs(save_dir, exist_ok=True)
    videos = collect_videos(input_path)
    if not videos:
        print(f"[ERROR] No videos found under '{input_path}'.")
        return

    suffix = build_param_suffix(tile_num=tile_num, max_disp=max_disp)

    print("=" * 64)
    print("StereoCrafter batch (models loaded once)")
    print(f"  input_path : {input_path}")
    print(f"  save_dir   : {save_dir}")
    print(f"  tile_num   : {tile_num}")
    print(f"  max_disp   : {max_disp}")
    print(f"  suffix     : {suffix if suffix else '<none, defaults>'}")
    print(f"  num_videos : {len(videos)}")
    print("=" * 64)

    # ---- Decide which stages we actually need ----
    # Non-default params are encoded into the Stage 1 output stem so Stage 2
    # (which derives its filenames from its input) automatically follows.
    pending = []
    for v in videos:
        name = Path(v).stem
        out_stem = f"{name}{suffix}"
        splat = os.path.join(save_dir, f"{out_stem}_splatting_results.mp4")
        final = os.path.join(save_dir, f"{out_stem}_inpainting_results_sbs.mp4")
        need_s1 = not os.path.exists(splat)
        need_s2 = not (skip_existing and os.path.exists(final))
        pending.append({
            "src": v,
            "name": name,
            "out_stem": out_stem,
            "splat": splat,
            "final": final,
            "need_s1": need_s1,
            "need_s2": need_s2,
        })

    any_s1 = any(p["need_s1"] and p["need_s2"] for p in pending)
    any_s2 = any(p["need_s2"] for p in pending)

    if not any_s2:
        print("[INFO] All videos already have final SBS outputs. Nothing to do.")
        return

    # ---- Stage 1 model (loaded only if needed) ----
    depthcrafter_demo = None
    if any_s1:
        print("\n[LOAD] DepthCrafter (Stage 1)...")
        t0 = time.time()
        depthcrafter_demo = DepthCrafterDemo(
            unet_path=depthcrafter_path,
            pre_trained_path=pre_trained_path,
        )
        print(f"[LOAD] DepthCrafter ready in {time.time() - t0:.1f}s")

    # ---- Run Stage 1 for all videos that need it ----
    for idx, job in enumerate(pending, 1):
        print(f"\n---------- [S1 {idx}/{len(pending)}] {job['name']} ----------")
        if not job["need_s2"]:
            print("  skip (final sbs exists)")
            continue
        if not job["need_s1"]:
            print("  skip (splatting result exists)")
            continue
        t0 = time.time()
        run_stage1_splatting(
            depthcrafter_demo,
            input_video_path=job["src"],
            output_video_path=job["splat"],
            max_disp=max_disp,
            process_length=process_length,
            batch_size=splatting_batch_size,
        )
        print(f"  stage1 done in {time.time() - t0:.1f}s -> {job['splat']}")

    # ---- Free Stage 1 GPU memory before loading Stage 2 ----
    if depthcrafter_demo is not None:
        del depthcrafter_demo
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Stage 2 pipeline ----
    print("\n[LOAD] StereoCrafter inpainting pipeline (Stage 2)...")
    t0 = time.time()
    pipeline = load_inpainting_pipeline(pre_trained_path, stereocrafter_path)
    print(f"[LOAD] StereoCrafter ready in {time.time() - t0:.1f}s")

    # ---- Run Stage 2 ----
    for idx, job in enumerate(pending, 1):
        print(f"\n---------- [S2 {idx}/{len(pending)}] {job['name']} ----------")
        if not job["need_s2"]:
            print("  skip (final sbs exists)")
            continue
        if not os.path.exists(job["splat"]):
            print(f"  [WARN] splatting result missing: {job['splat']}")
            continue
        t0 = time.time()
        out_path = run_stage2_inpainting(
            pipeline,
            input_video_path=job["splat"],
            save_dir=save_dir,
            frames_chunk=frames_chunk,
            overlap=overlap,
            tile_num=tile_num,
        )
        print(f"  stage2 done in {time.time() - t0:.1f}s -> {out_path}")

    print("\n" + "=" * 64)
    print(f"All done. Results in: {save_dir}")
    print("=" * 64)


if __name__ == "__main__":
    Fire(main)
