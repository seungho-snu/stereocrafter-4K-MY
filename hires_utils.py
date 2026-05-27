"""
Shared utilities for the hires fusion pipeline.

Split-script design (stage12 / stage3 / stage456) requires a common place
for I/O helpers, parameter-suffix encoding, and path construction so that
each stage writes files the next stage can find deterministically.
"""

from __future__ import annotations
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import cv2


# =============================================================================
# Filename suffix for non-default parameter encoding
# =============================================================================
def build_param_suffix(
    *,
    max_disp: float = 20.0,
    depth_res: int = 1920,
    upscale_method: str = "bicubic",
    tile_num: int = 2,
    depth_dilate_size: int = 0,
    soft_mask_dilate_size: int = 0,
    mask_dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    color_match: bool = True,
    color_match_method: str = "meanstd",
    boundary_dither: bool = False,
    dither_amount: int = 2,
    dither_pattern: str = "uniform",
    dither_region: str = "transition",
    dither_edge_aware: bool = False,
    zero_depth: float = 0.0,
    scale_factor: float = 1.0,
    full: bool = False,
    include_fusion: bool = True,
) -> str:
    """
    Encode hires-fusion params into a filename suffix.

    When `full=False` (default), only non-default values are emitted, so a
    plain run produces an empty suffix and clean filenames. This is the
    backward-compatible behavior and the right choice when you want
    skip_existing to reuse cached intermediates across many runs.

    When `full=True`, EVERY in-scope param is emitted regardless of whether
    it equals its default. Use this when you want self-documenting filenames
    (i.e. you can read the exact parameter set off the filename without
    consulting any sidecar metadata). Note that turning `full` on changes
    every output filename, which means skip_existing will not match files
    produced with `full=False` -- those will be recomputed.

    `include_fusion` controls scope. When True (default), fusion params
    (mask_dilate_size / blur_ksize / blur_sigma / soft_mask_dilate_size)
    are included in the suffix. When False, only upstream params are
    included -- this is what stage 1-2 / stage 3 callers want, since their
    outputs do not depend on fusion tuning.

    Suffix codes:
        md{N}  --max_disp
        dr{N}  --depth_res
        up{xxx} --upscale_method (3-letter)
        tn{N}  --tile_num
        zd{N}  --zero_depth (percent int; default 0 = pure pop-out, depth=0→disp=0)
        sf{N}  --scale_factor (default 1.0 = max_disp keeps cap meaning)
        dd{N}  --depth_dilate_size           (4K depth dilation)
        pd{N}  --mask_dilate_size            (pre-blur dilate)
        bk{N}  --blur_ksize
        bs{σ}  --blur_sigma
        sd{N}  --soft_mask_dilate_size       (post-blur, soft-mask dilate)
        cm     --color_match=True with method='mean'   (presence-only flag)
        cmms   --color_match=True with method='meanstd'  (Reinhard mean+std)
        cmb    --color_match=True with method='boundary' (per-hole ring stats)
        cmlms  --color_match=True with method='lab_meanstd' (Reinhard in CIELAB)
        cmlb   --color_match=True with method='lab_boundary' (per-hole ring in CIELAB)
        cmp    --color_match=True with method='poisson'  [DEPRECATED]
               -- the poisson method has been deprecated due to per-frame
               -- fallback-branch toggling that causes visible flicker.
               -- The dispatcher in stage456_fusion_sbs._apply_color_match
               -- now redirects 'poisson' to 'meanstd'. This builder still
               -- recognizes the 'cmp' code when reading existing legacy
               -- files, but a new request for method='poisson' will get
               -- the 'cmms' suffix (matching the actual output content).
        dth{N}     boundary_dither=True, pattern=uniform, region=transition
        dthb{N}    boundary_dither=True, pattern=bayer (replaces 'dth')
        dth{N}h    dither_region='hole' (suffix 'h')
        dth{N}g    dither_region='global' (suffix 'g')
        dth{N}e    dither_edge_aware=True (suffix 'e')
                   Modifiers combine, e.g. dthb4he = bayer, hole, edge-aware,
                   amount 4. Only emitted when boundary_dither is on.
    """
    bits = []
    if full or max_disp != 20.0:
        bits.append(f"md{int(max_disp)}" if max_disp == int(max_disp) else f"md{max_disp}")
    if full or depth_res != 1920:
        bits.append(f"dr{depth_res}")
    if full or upscale_method != "bicubic":
        bits.append(f"up{upscale_method[:3]}")
    if full or tile_num != 2:
        bits.append(f"tn{tile_num}")
    if full or zero_depth != 0.0:
        # encode as percent int (0.30 -> zd30, 0.50 -> zd50)
        bits.append(f"zd{int(round(zero_depth * 100))}")
    if full or scale_factor != 1.0:
        sf = int(scale_factor) if float(scale_factor) == int(scale_factor) else scale_factor
        bits.append(f"sf{sf}")
    if full or (depth_dilate_size and depth_dilate_size > 0):
        bits.append(f"dd{int(depth_dilate_size)}")
    if include_fusion:
        if full or mask_dilate_size != 5:
            bits.append(f"pd{int(mask_dilate_size)}")
        if full or blur_ksize != 21:
            bits.append(f"bk{int(blur_ksize)}")
        if full or blur_sigma != 7.0:
            bs = int(blur_sigma) if float(blur_sigma) == int(blur_sigma) else blur_sigma
            bits.append(f"bs{bs}")
        if full or (soft_mask_dilate_size and soft_mask_dilate_size > 0):
            bits.append(f"sd{int(soft_mask_dilate_size)}")
        if full or color_match:
            # method -> short suffix code; backward-compat: cm == cm_mean.
            # 'poisson' is deprecated; the dispatcher redirects it to
            # 'meanstd', so the suffix here matches the actual output
            # content (cmms) rather than the requested name.
            method_codes = {
                "mean": "cm",
                "meanstd": "cmms",
                "boundary": "cmb",
                "lab_meanstd": "cmlms",
                "lab_boundary": "cmlb",
                "poisson": "cmms",  # deprecated -> meanstd
            }
            if color_match:
                code = method_codes.get(color_match_method.lower(), "cm")
                bits.append(code)
            else:
                bits.append("cm0")
        if full or boundary_dither:
            # dth{N} indicates boundary dithering with amount N. Only
            # emitted when on, so the suffix stays empty for normal runs.
            # dither_amount=0 effectively disables the effect even when
            # the flag is True, so don't bother encoding in that case.
            if boundary_dither and dither_amount > 0:
                # Base: dth (uniform) or dthb (bayer). The pattern code
                # immediately precedes the amount integer so the suffix
                # stays compact for the common case (dth2 / dthb2) while
                # remaining unambiguous in sweeps.
                pat = dither_pattern.lower()
                if pat == "bayer":
                    bits.append(f"dthb{int(dither_amount)}")
                else:
                    # 'uniform' or unknown -> default code
                    bits.append(f"dth{int(dither_amount)}")
                # Region modifier appended as a suffix letter when not
                # the default 'transition'. 'h' = hole, 'g' = global.
                region = dither_region.lower()
                if region == "hole":
                    bits[-1] = bits[-1] + "h"
                elif region == "global":
                    bits[-1] = bits[-1] + "g"
                # Edge-aware modifier appended as 'e' when on.
                if dither_edge_aware:
                    bits[-1] = bits[-1] + "e"
    return ("_" + "_".join(bits)) if bits else ""


# =============================================================================
# v2 suffix encoding with depth-model identity
# =============================================================================
def _depth_model_bit(
    depth_model: str = "depthcrafter",
    dav2_size: str = "large",
    depth_path: str | None = None,
) -> str:
    """Build the dm-bit fragment for the v2 suffix.

    Returns a SHORT identifier encoding which depth source is being used.
    For depthcrafter (default), returns empty string -- so legacy filenames
    are unchanged when only DepthCrafter is used.

    Encoding:
        depthcrafter           -> ""               (default, empty)
        dav2 size=large        -> "dmdav2l"
        dav2 size=giant        -> "dmdav2g"
        external path=foo.npz  -> "dmext_foo"
        external path=foo_dir/ -> "dmext_foo"      (basename of dir)
    """
    if depth_model == "depthcrafter":
        return ""
    if depth_model == "dav2":
        # one-char abbreviation: small=s, base=b, large=l, giant=g
        c = (dav2_size or "large")[0].lower()
        if c not in ("s", "b", "l", "g"):
            c = "l"
        return f"dmdav2{c}"
    if depth_model == "external":
        if depth_path:
            from pathlib import Path
            stem = Path(depth_path.rstrip(os.sep)).stem
            # sanitize: keep [A-Za-z0-9_-]; everything else -> _
            stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_"
                           for ch in stem)
            stem = stem[:24]  # keep filenames bounded
            return f"dmext_{stem}" if stem else "dmext"
        return "dmext"
    raise ValueError(f"Unknown depth_model: {depth_model!r}")


def build_param_suffix_v2(
    *,
    depth_model: str = "depthcrafter",
    dav2_size: str = "large",
    depth_path: str | None = None,
    **kwargs,
) -> str:
    """v2 suffix that prepends a `_dm{name}` bit to identify the depth source.

    Wraps `build_param_suffix(**kwargs)` so all existing param encoding is
    preserved. When depth_model='depthcrafter' (the default), the dm-bit
    is empty and the result is byte-identical to `build_param_suffix(**kwargs)`,
    keeping pre-feature filenames stable.

    The dm-bit is always placed first (right after the leading underscore) so
    files group naturally when listed:
        camel_stage2_4k_warped_dmdav2l_md10_dr1024.mp4

    Example:
        build_param_suffix_v2(depth_model='dav2', dav2_size='large') -> '_dmdav2l'
        build_param_suffix_v2(depth_model='dav2', dav2_size='large', max_disp=10.0)
            -> '_dmdav2l_md10'
        build_param_suffix_v2(depth_model='external', depth_path='./marigold.npz')
            -> '_dmext_marigold'
    """
    base = build_param_suffix(**kwargs)
    dm = _depth_model_bit(depth_model=depth_model, dav2_size=dav2_size,
                          depth_path=depth_path)
    if not dm:
        return base
    if base:
        # base already starts with "_"; insert dm right after it
        return f"_{dm}{base}"
    return f"_{dm}"


# =============================================================================
# Deterministic paths for all stage outputs
# =============================================================================
def stage_paths(save_dir: str, stem: str, suffix: str, suffix_456: str | None = None) -> dict:
    """
    Return canonical per-stage output paths for a given video stem.

    Each stage reads from these paths and writes to them, so skip_existing
    works by checking file existence, and separate stages can be re-run
    individually.

    `suffix` is applied to Stage 1-2 and Stage 3 paths (i.e. files that
    Stage 4-6 reads as inputs).

    `suffix_456` (optional) is applied to Stage 4-6 output paths only.
    If None, it falls back to `suffix`. This split exists so that params
    which only affect fusion (e.g. soft_mask_dilate_size) can produce
    separate Stage 4-6 filenames without forcing upstream re-runs.
    """
    if suffix_456 is None:
        suffix_456 = suffix
    base = os.path.join(save_dir, stem)
    return {
        # Stage 1-2 outputs (CUDA heavy: DepthCrafter + Forward_Warp)
        "warped":      f"{base}_stage2_4k_warped{suffix}.mp4",
        "mask":        f"{base}_stage2_4k_mask{suffix}.mp4",
        "depthvis":    f"{base}_stage2_depthvis{suffix}.mp4",
        "stage12_meta": f"{base}_stage2_meta{suffix}.txt",  # records H/W/fps/N

        # Stage 1-2 debug outputs (only written when --debug_dilation is on
        # AND depth_dilate_size > 0). They capture the pre-dilation state of
        # depth vis, warped view, and occlusion mask so the user can compare
        # against the post-dilation versions above.
        "depthvis_pre":      f"{base}_stage2_depthvis_predilate{suffix}.mp4",
        "warped_pre":        f"{base}_stage2_4k_warped_predilate{suffix}.mp4",
        "mask_pre":          f"{base}_stage2_4k_mask_predilate{suffix}.mp4",
        "dilate_debug_grid": f"{base}_stage2_dilate_debug_grid{suffix}.mp4",

        # Stage 3 outputs (CUDA heavy: StereoCrafter Stage 2 UNet)
        "grid":        f"{base}_stage3_1920_grid{suffix}.mp4",
        # StereoCrafter's inpainting_inference.py appends '_inpainting_results_sbs'
        # to the input video's stem when writing the SBS result.
        "inpaint_sbs": f"{base}_stage3_1920_grid{suffix}_inpainting_results_sbs.mp4",

        # Stage 4-6 outputs (CPU: upsample + fusion + SBS compose).
        # These use suffix_456 so that params affecting only fusion (e.g.
        # soft_mask_dilate_size -> 'sd{N}') produce separate output files
        # without invalidating Stage 1-2 / Stage 3 results upstream.
        "fused":       f"{base}_stage5_4k_fused_right{suffix_456}.mp4",
        "final":       f"{base}_final_sbs_halfwidth{suffix_456}.mp4",

        # Stage 4-6 debug outputs (only written when --debug_fusion is True).
        # These expose the fusion weight at two stages (before and after the
        # float-soft dilation) and the fused result for each, so the effect
        # of soft_mask_dilate_size on boundary blending can be inspected.
        "soft_weight_pre":   f"{base}_stage5_soft_weight_pre{suffix_456}.mp4",
        "soft_weight_post":  f"{base}_stage5_soft_weight_post{suffix_456}.mp4",
        "fused_pre":         f"{base}_stage5_fused_pre{suffix_456}.mp4",
        "fusion_debug_grid": f"{base}_stage5_fusion_debug_grid{suffix_456}.mp4",

        # Stage 4-6 color-match debug outputs (only written when
        # --debug_color_match is True). These expose the inpaint_right_4k
        # tensor immediately BEFORE and AFTER the color-match step, so the
        # effect of each color_match_method on raw SVD bias can be measured
        # quantitatively (vs splat in non-hole regions, where the bias is
        # otherwise erased by fusion).
        #
        # cm_pre is independent of color_match_method (always the raw SVD
        # output upsampled to 4K), so it shares the upstream suffix to allow
        # cache sharing across method sweeps.
        # cm_post varies with method, so it uses the full stage 4-6 suffix.
        "cm_pre":            f"{base}_stage5_inpaint_right_4k_cm_pre{suffix}.mp4",
        "cm_post":           f"{base}_stage5_inpaint_right_4k_cm_post{suffix_456}.mp4",

        # Debug log from StereoCrafter Stage 2 subprocess
        "stage3_log":  f"{base}_stage3_stderr{suffix}.log",
    }


# =============================================================================
# Video I/O — ffmpeg-based to avoid OpenCV mp4v 4K incompatibility with decord
# =============================================================================
def _read_frames_pyav(path: str, process_length: int = -1,
                      width: int | None = None, height: int | None = None
                      ) -> tuple[np.ndarray, float, int, int]:
    """PyAV-based decoder used as fallback when decord cannot handle the codec
    (notably AV1, which decord PyPI wheels lack a decoder for). Returns
    (frames_uint8_rgb (N,H,W,3), fps, original_h, original_w).

    If `width`/`height` are given, frames are resized post-decode with cv2 so
    the caller can avoid accumulating native-resolution arrays. (decord's
    VideoReader(width=, height=) trick has no PyAV equivalent — decode happens
    at native resolution, then cv2.resize.)
    """
    import av
    import cv2
    container = av.open(path)
    try:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        oh, ow = stream.height, stream.width
        frames = []
        for i, frame in enumerate(container.decode(video=0)):
            if process_length > 0 and i >= process_length:
                break
            arr = frame.to_ndarray(format="rgb24")  # (H, W, 3) uint8
            if width is not None and (arr.shape[1] != width or arr.shape[0] != height):
                arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(arr)
    finally:
        container.close()
    if not frames:
        raise RuntimeError(f"PyAV decoded zero frames from {path}")
    return np.stack(frames), fps, oh, ow


def read_video(path: str, process_length: int = -1) -> tuple[np.ndarray, float]:
    """Read the entire video to (N, H, W, 3) uint8 RGB. Returns (frames, fps).

    Tries decord first (fast path for H.264/H.265). Falls back to PyAV when
    decord raises — this covers AV1 inputs, since decord PyPI wheels do not
    bundle an AV1 decoder and fail with `DECORDError: cannot find video stream
    with wanted index: -1`.
    """
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(path, ctx=cpu(0))
        fps = float(vr.get_avg_fps())
        n = len(vr) if process_length < 0 else min(process_length, len(vr))
        frames = vr.get_batch(list(range(n))).asnumpy()
        return frames, fps
    except Exception as e:
        print(f"[read_video] decord failed ({type(e).__name__}: {str(e)[:120]}); "
              f"PyAV fallback for {path}")
        frames, fps, _oh, _ow = _read_frames_pyav(path, process_length=process_length)
        return frames, fps


def write_video_ffmpeg(path: str, frames: np.ndarray, fps: float, crf: int = 16) -> None:
    """
    Write (N, H, W, 3) uint8 RGB to path using libx264 yuv420p via ffmpeg.

    Prefer over OpenCV's mp4v, which produces decord-incompatible files at 4K.

    Color matrix is explicitly tagged BT.709 (standard for HD/4K) with limited
    (TV) range. Without these tags, decoders fall back to size-based heuristics
    and the same content can be decoded with different matrices in different
    pipeline stages, producing visible color mismatch in fused outputs. The
    rgb24 input plus -colorspace bt709 -color_range tv tells ffmpeg to convert
    to YUV with the BT.709 matrix and tag the file accordingly, so any decoder
    (decord, ffmpeg, OpenCV) reverses the conversion identically.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    N, H, W, _ = frames.shape
    if shutil.which("ffmpeg") is None:
        print("[write_video] ffmpeg not found, using cv2 mp4v fallback")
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
        # Explicit BT.709 color metadata: drives the rgb24 -> yuv420p matrix
        # used at encode AND tags the output stream so decoders apply the
        # same matrix in reverse. Limited (TV) range matches typical mp4
        # workflows and what most hardware decoders assume by default.
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        "-an", path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc} for {path}")


def write_meta(path: str, *, H: int, W: int, fps: float, N: int) -> None:
    """Save a tiny text file recording original video dimensions for downstream stages."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"H {H}\nW {W}\nfps {fps}\nN {N}\n")


def read_meta(path: str) -> dict:
    """Read the meta file from stage 1-2."""
    d = {}
    with open(path) as f:
        for line in f:
            k, v = line.strip().split(maxsplit=1)
            d[k] = v
    return {
        "H": int(d["H"]),
        "W": int(d["W"]),
        "fps": float(d["fps"]),
        "N": int(d["N"]),
    }


# =============================================================================
# Image ops used by multiple stages
# =============================================================================
INTERP_MAP = {
    "bicubic":  cv2.INTER_CUBIC,
    "lanczos":  cv2.INTER_LANCZOS4,
    "bilinear": cv2.INTER_LINEAR,
    "area":     cv2.INTER_AREA,
}


def supported_video_ext() -> tuple[str, ...]:
    """Video file extensions that the batch runner picks up."""
    return (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")


def list_videos_in_folder(folder: str) -> list[str]:
    """Return sorted list of video file paths inside a folder (non-recursive)."""
    exts = supported_video_ext()
    out = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and name.lower().endswith(exts):
            out.append(p)
    return out


def resolve_input(input_arg: str) -> list[str]:
    """
    Accept a file OR a folder.

    - File: return [input_arg] if extension is a known video format.
    - Folder: return sorted list of videos inside it.
    - Missing: raise.
    """
    if not os.path.exists(input_arg):
        raise FileNotFoundError(f"input does not exist: {input_arg}")
    if os.path.isfile(input_arg):
        if input_arg.lower().endswith(supported_video_ext()):
            return [input_arg]
        raise ValueError(
            f"not a recognized video file: {input_arg} "
            f"(expected {supported_video_ext()})"
        )
    if os.path.isdir(input_arg):
        vids = list_videos_in_folder(input_arg)
        if not vids:
            raise FileNotFoundError(
                f"no videos found in {input_arg} "
                f"(looking for {supported_video_ext()})"
            )
        return vids
    raise ValueError(f"input is neither file nor directory: {input_arg}")
