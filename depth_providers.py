"""
Pluggable depth-source backends for the hi-res fusion pipeline.

Three providers, each returning the SAME tuple shape so the rest of the
pipeline (forward warp, dilate, write, debug grid) does not care where the
depth came from:

    (depth_4k, vis_f32, fps, n)
        depth_4k  : (N, H, W) float32 in [0, 1], video-global normalized,
                    inverse-depth convention (closer = larger value)
        vis_f32   : (N, H, W, 3) float32 in [0, 1], colorized depth
        fps       : float
        n         : int

Providers
---------
DepthCrafterProvider     -- the existing path. Bit-exact equivalent of
                            the in-line _run_depthcrafter() previously inside
                            stage12_depth_splat.py.
DepthAnythingV2Provider  -- per-frame DAv2 with two backends:
                              backend='native' : uses dependency/Depth-Anything-V2
                                                 submodule + local .pth checkpoint.
                                                 Default. Needs
                                                     git submodule update --init
                                                     and weights/depth_anything_v2_<enc>.pth
                              backend='hf'     : uses HuggingFace transformers.
                                                 Needs `pip install transformers`.
                                                 No submodule, auto-downloads
                                                 weights to ~/.cache/huggingface.
ExternalDepthProvider    -- reads pre-computed depth from disk. Auto-detects:
                              .npz file (key 'depth')
                              directory of *.npy
                              directory of *.png  (8 or 16-bit grayscale)

CLAUDE.md compliance
--------------------
This module is purely additive. It does not modify upstream
StereoCrafter files (`inpainting_inference.py`, `depth_splatting_inference.py`)
nor the existing `stage12_depth_splat.py`. The factory `make_provider()` is
the single entry point used by `stage12_depth_v2.py`.
"""

from __future__ import annotations
import os
import sys
import gc
import glob
from abc import ABC, abstractmethod
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# Abstract base
# ============================================================================
class DepthProvider(ABC):
    """All providers normalize their output to the same convention so
    downstream stages (splat, dilate, vis) work transparently."""

    @abstractmethod
    def get_depth(
        self,
        input_video: str,
        target_h: int,
        target_w: int,
        process_length: int = -1,
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        """Return (depth_4k, vis_f32, fps, n).

        depth_4k must be:
            - shape (n, target_h, target_w)
            - float32 in [0, 1]
            - video-global normalized (NEVER per-frame)
            - inverse-depth convention (closer pixel -> larger value)
        """
        ...


def _video_global_normalize(d: np.ndarray) -> np.ndarray:
    """Normalize entire (N, H, W) volume by global min/max -> [0, 1]."""
    return (d - d.min()) / (d.max() - d.min() + 1e-8)


def _temporal_smooth(d: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along time axis. Re-normalize after to keep [0,1]."""
    if sigma <= 0:
        return d
    from scipy.ndimage import gaussian_filter1d
    d = gaussian_filter1d(d, sigma=sigma, axis=0)
    return _video_global_normalize(d)


def _bicubic_upsample_to(depth_low: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """(N, h, w) float32 -> (N, target_h, target_w) float32 via bicubic on CUDA."""
    t = torch.from_numpy(depth_low).unsqueeze(1).float().contiguous().cuda()
    t_up = F.interpolate(t, size=(target_h, target_w),
                         mode="bicubic", align_corners=False)
    out = t_up.cpu().numpy()[:, 0]
    del t, t_up
    torch.cuda.empty_cache()
    return out


def _colorize_depth(depth_4k: np.ndarray) -> np.ndarray:
    """Colorize using DepthCrafter's vis_sequence_depth (Spectral colormap)."""
    # We reuse DepthCrafter's vis function for consistent visual style across
    # all backends. This is a pure utility (no model load).
    from dependency.DepthCrafter.depthcrafter.utils import vis_sequence_depth
    return vis_sequence_depth(depth_4k)


# ============================================================================
# DepthCrafter (existing path, repackaged)
# ============================================================================
class DepthCrafterProvider(DepthProvider):
    """Bit-exact equivalent of the original _run_depthcrafter() in
    stage12_depth_splat.py. Kept here so the new dispatcher can use it without
    importing private functions from the original module."""

    def __init__(
        self,
        depth_res: int = 1920,
        depthcrafter_path: str = "./weights/DepthCrafter",
        pre_trained_path: str = "./weights/stable-video-diffusion-img2vid-xt-1-1",
    ):
        self.depth_res = depth_res
        self.dc_path = depthcrafter_path
        self.svd_path = pre_trained_path

    def get_depth(self, input_video, target_h, target_w, process_length=-1):
        from dependency.DepthCrafter.depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
        from dependency.DepthCrafter.depthcrafter.unet import (
            DiffusersUNetSpatioTemporalConditionModelDepthCrafter,
        )
        from diffusers.training_utils import set_seed

        # Try decord (fast: in-decode resize via VideoReader(width=, height=)).
        # Fall back to PyAV for codecs decord can't handle (AV1).
        # DepthCrafter / SVD requires 64-multiple dims.
        try:
            from decord import VideoReader, cpu
            vid = VideoReader(input_video, ctx=cpu(0))
            oh, ow = vid.get_batch([0]).shape[1:3]
            fps = float(vid.get_avg_fps())
            scale = self.depth_res / max(oh, ow)
            h = round(oh * scale / 64) * 64
            w = round(ow * scale / 64) * 64
            vid2 = VideoReader(input_video, ctx=cpu(0), width=w, height=h)
            n = len(vid2) if process_length < 0 else min(process_length, len(vid2))
            frames = vid2.get_batch(list(range(n))).asnumpy().astype("float32") / 255.0
        except Exception as e:
            print(f"[DepthCrafter] decord failed "
                  f"({type(e).__name__}: {str(e)[:120]}); PyAV fallback")
            from hires_utils import _read_frames_pyav
            import av
            _c = av.open(input_video)
            try:
                _s = _c.streams.video[0]
                oh, ow = _s.height, _s.width
                fps = float(_s.average_rate)
            finally:
                _c.close()
            scale = self.depth_res / max(oh, ow)
            h = round(oh * scale / 64) * 64
            w = round(ow * scale / 64) * 64
            frames_u8, _fps2, _, _ = _read_frames_pyav(
                input_video, process_length=process_length, width=w, height=h)
            frames = frames_u8.astype("float32") / 255.0
            n = frames.shape[0]
        print(f"[DepthCrafter] {oh}x{ow} -> depth_res {h}x{w}, frames={n}")

        set_seed(42)
        unet = DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
            self.dc_path, low_cpu_mem_usage=True, torch_dtype=torch.float16,
        )
        pipe = DepthCrafterPipeline.from_pretrained(
            self.svd_path, unet=unet, torch_dtype=torch.float16, variant="fp16",
        )
        pipe.enable_model_cpu_offload()
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception as e:
            print(f"[DepthCrafter] xformers not enabled: {e}")
        pipe.enable_attention_slicing()

        with torch.inference_mode():
            res = pipe(
                frames, height=frames.shape[1], width=frames.shape[2],
                output_type="np", guidance_scale=1.2, num_inference_steps=8,
                window_size=70, overlap=25,
            ).frames[0]
        depth_low = res.sum(-1) / res.shape[-1]   # (N, h, w)

        depth_up = _bicubic_upsample_to(depth_low, target_h, target_w)
        depth_up = _video_global_normalize(depth_up)
        vis = _colorize_depth(depth_up)

        del pipe, unet
        torch.cuda.empty_cache()
        gc.collect()
        return depth_up, vis, fps, n


# ============================================================================
# Depth Anything V2  (native + HF backends)
# ============================================================================
class DepthAnythingV2Provider(DepthProvider):
    """Per-frame Depth Anything V2.

    backend='native': uses the official repo at dependency/Depth-Anything-V2.
                      Requires
                          git submodule update --init dependency/Depth-Anything-V2
                          weights/depth_anything_v2_<enc>.pth   (download from HF Hub)
    backend='hf':     uses transformers' depth-estimation pipeline.
                      Auto-downloads weights to HF cache.

    Sizing convention follows DAv2 official: `input_size` is the SHORT-side
    target (analogous to DAv2's `--image-size`), with the long side scaled
    proportionally and both snapped to multiples of 14 (ViT patch size).
    Defaults: `input_size=1078` (= 14 x 77), which matches the short side of
    1080p input almost exactly, and downsamples 4K (short=2160) by 2x.

    Per-frame inference loses the temporal coherence that DepthCrafter's
    video-diffusion gives, so `temporal_sigma > 0` is strongly recommended
    for video input (typical: 1.0 ~ 2.0).
    """

    # Native config dicts (copied from official Depth-Anything-V2 README)
    NATIVE_CFG = {
        "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }
    SIZE_TO_ENC = {"small": "vits", "base": "vitb", "large": "vitl", "giant": "vitg"}

    def __init__(
        self,
        size: str = "large",
        backend: str = "native",
        checkpoint_path: Optional[str] = None,
        input_size: int = 1078,
        temporal_sigma: float = 1.5,
        batch_size: int = 4,
    ):
        if size not in self.SIZE_TO_ENC:
            raise ValueError(f"--dav2_size must be one of {list(self.SIZE_TO_ENC)}, got {size!r}")
        if backend not in ("native", "hf"):
            raise ValueError(f"--dav2_backend must be 'native' or 'hf', got {backend!r}")
        self.size = size
        self.backend = backend
        self.checkpoint_path = checkpoint_path
        self.input_size = input_size
        self.temporal_sigma = temporal_sigma
        self.batch_size = batch_size

        if backend == "native":
            self._init_native()
        else:
            self._init_hf()

    def _init_native(self):
        # Add submodule path so `from depth_anything_v2.dpt import ...` resolves.
        repo_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "dependency", "Depth-Anything-V2",
        )
        if not os.path.exists(os.path.join(repo_path, "depth_anything_v2", "dpt.py")):
            raise FileNotFoundError(
                f"DAv2 native backend selected but submodule not found at {repo_path}.\n"
                f"Run: git submodule update --init dependency/Depth-Anything-V2"
            )
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from depth_anything_v2.dpt import DepthAnythingV2

        enc = self.SIZE_TO_ENC[self.size]
        cfg = self.NATIVE_CFG[enc]
        self.model = DepthAnythingV2(**cfg)

        ckpt = self.checkpoint_path or f"./weights/depth_anything_v2_{enc}.pth"
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"DAv2 checkpoint not found: {ckpt}\n"
                f"Download from "
                f"https://huggingface.co/depth-anything/Depth-Anything-V2-{self.size.title()}"
                f"/resolve/main/depth_anything_v2_{enc}.pth"
            )
        sd = torch.load(ckpt, map_location="cpu")
        self.model.load_state_dict(sd)
        self.model = self.model.cuda().eval()
        # Note: DAv2's infer_image() does its own preprocess in fp32. We keep
        # the model in fp32 to avoid monkey-patching its input pipeline. vitl
        # is ~390M params, comfortable on a single 24GB GPU.
        print(f"[DAv2-native] loaded {enc} from {ckpt}")

    def _init_hf(self):
        try:
            from transformers import pipeline
        except ImportError as e:
            raise ImportError(
                "transformers is required for --dav2_backend hf. "
                "Install it with: pip install transformers"
            ) from e
        model_id = f"depth-anything/Depth-Anything-V2-{self.size.title()}-hf"
        self.pipe = pipeline(
            "depth-estimation",
            model=model_id,
            device=0,
            torch_dtype=torch.float16,
        )
        print(f"[DAv2-hf] loaded {model_id}")

    # -------- inference --------
    def get_depth(self, input_video, target_h, target_w, process_length=-1):
        import cv2

        # Short-side scaling, mirroring DAv2's official `image2tensor` Resize
        # (resize_method='lower_bound'): short side becomes input_size, long
        # side scales proportionally. Both then snapped to multiples of 14
        # (ViT patch size).
        #
        # Try decord first (fast: in-decode resize via VideoReader(width=,
        # height=)). Fall back to PyAV for codecs decord can't handle (AV1).
        try:
            from decord import VideoReader, cpu
            vid = VideoReader(input_video, ctx=cpu(0))
            oh, ow = vid.get_batch([0]).shape[1:3]
            fps = float(vid.get_avg_fps())
            scale = self.input_size / min(oh, ow)
            h = round(oh * scale / 14) * 14
            w = round(ow * scale / 14) * 14
            vid2 = VideoReader(input_video, ctx=cpu(0), width=w, height=h)
            n = len(vid2) if process_length < 0 else min(process_length, len(vid2))
            frames_np = vid2.get_batch(list(range(n))).asnumpy()  # (n,h,w,3) uint8 RGB
        except Exception as e:
            print(f"[DAv2-{self.backend}] decord failed "
                  f"({type(e).__name__}: {str(e)[:120]}); PyAV fallback")
            from hires_utils import _read_frames_pyav
            import av
            # Probe original dims/fps without decoding the whole stream
            _c = av.open(input_video)
            try:
                _s = _c.streams.video[0]
                oh, ow = _s.height, _s.width
                fps = float(_s.average_rate)
            finally:
                _c.close()
            scale = self.input_size / min(oh, ow)
            h = round(oh * scale / 14) * 14
            w = round(ow * scale / 14) * 14
            frames_np, _fps2, _, _ = _read_frames_pyav(
                input_video, process_length=process_length, width=w, height=h)
            n = frames_np.shape[0]
        short_in, long_in = min(oh, ow), max(oh, ow)
        short_out, long_out = min(h, w), max(h, w)
        print(f"[DAv2-{self.backend}] {oh}x{ow} (short={short_in}) "
              f"-> {h}x{w} (short={short_out}, input_size={self.input_size}), "
              f"frames={n}")

        depth_low = np.empty((n, h, w), dtype=np.float32)
        if self.backend == "native":
            with torch.inference_mode():
                for i in range(n):
                    bgr = cv2.cvtColor(frames_np[i], cv2.COLOR_RGB2BGR)
                    # We already pre-resized to a 14-multiple at the requested
                    # short-side. DAv2's internal image2tensor Resize is a
                    # no-op in that case. Pass input_size for correctness.
                    d = self.model.infer_image(bgr, input_size=self.input_size)
                    if d.shape != (h, w):
                        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
                    depth_low[i] = d.astype(np.float32)
        else:  # hf
            from PIL import Image
            with torch.inference_mode():
                for i in range(0, n, self.batch_size):
                    j = min(i + self.batch_size, n)
                    pils = [Image.fromarray(frames_np[k]) for k in range(i, j)]
                    outs = self.pipe(pils)
                    for k, o in enumerate(outs):
                        d = o["predicted_depth"]
                        if isinstance(d, torch.Tensor):
                            d = d.float().cpu().numpy()
                        if d.ndim == 3:
                            d = d.squeeze(0)
                        if d.shape != (h, w):
                            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
                        depth_low[i + k] = d

        depth_up = _bicubic_upsample_to(depth_low, target_h, target_w)
        depth_up = _video_global_normalize(depth_up)
        depth_up = _temporal_smooth(depth_up, self.temporal_sigma)
        vis = _colorize_depth(depth_up)

        gc.collect()
        return depth_up, vis, fps, n


# ============================================================================
# External depth file reader (model-agnostic)
# ============================================================================
class ExternalDepthProvider(DepthProvider):
    """Reads pre-computed depth from disk. Format auto-detected from path:

        path/foo.npz                  -> single .npz file, key 'depth' shape (N, h, w)
        path/foo_depth/0000.npy ...   -> per-frame .npy float32, sorted lexically
        path/foo_depth/0000.png ...   -> per-frame grayscale PNG (8 or 16-bit)

    Conventions:
        - Internally we always end up with INVERSE-DEPTH (closer = larger).
        - If your source is metric depth (e.g. Depth Pro outputs meters where
          larger = farther), pass invert=True.
        - File frame count must match input video frame count, OR we
          truncate to the shorter and warn.
    """

    def __init__(
        self,
        depth_path: str,
        invert: bool = False,
        temporal_sigma: float = 0.0,
    ):
        self.depth_path = depth_path
        self.invert = invert
        self.temporal_sigma = temporal_sigma

    def _load_array(self) -> np.ndarray:
        p = self.depth_path
        if not os.path.exists(p):
            raise FileNotFoundError(f"--depth_path not found: {p}")

        # Single .npz
        if os.path.isfile(p) and p.lower().endswith(".npz"):
            data = np.load(p)
            keys = list(data.keys())
            if "depth" not in keys:
                raise KeyError(
                    f"{p}: .npz must contain a 'depth' array. Found keys: {keys}"
                )
            arr = np.asarray(data["depth"], dtype=np.float32)
            print(f"[external] .npz {p}, shape={arr.shape}")
            return arr

        # Directory of per-frame files
        if os.path.isdir(p):
            npy_files = sorted(glob.glob(os.path.join(p, "*.npy")))
            if npy_files:
                arr = np.stack([np.load(f).astype(np.float32) for f in npy_files])
                print(f"[external] {len(npy_files)} .npy frames from {p}, "
                      f"shape={arr.shape}")
                return arr

            png_files = sorted(glob.glob(os.path.join(p, "*.png")))
            if png_files:
                import cv2
                arrs = []
                for f in png_files:
                    img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
                    if img is None:
                        raise IOError(f"Failed to read {f}")
                    if img.ndim == 3:
                        img = img.mean(axis=-1)
                    if img.dtype == np.uint16:
                        d = img.astype(np.float32) / 65535.0
                    elif img.dtype == np.uint8:
                        d = img.astype(np.float32) / 255.0
                    else:
                        d = img.astype(np.float32)
                    arrs.append(d)
                arr = np.stack(arrs)
                print(f"[external] {len(png_files)} PNG frames from {p}, "
                      f"shape={arr.shape}, source_dtype={img.dtype}")
                return arr

            raise FileNotFoundError(
                f"{p}: directory contains no .npy or .png files"
            )

        raise ValueError(
            f"--depth_path must be an .npz file or a directory of .npy/.png frames. Got: {p}"
        )

    def get_depth(self, input_video, target_h, target_w, process_length=-1):
        depth_low = self._load_array()              # (N, h, w) float32

        # Sign convention: ensure inverse-depth (closer = larger)
        if self.invert:
            depth_low = depth_low.max() - depth_low

        # Probe video metadata (fps + frame count). Try decord first, fall back
        # to PyAV for codecs decord can't handle (AV1). We don't need pixel
        # data here — only fps and len() — so the PyAV path is metadata-only.
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(input_video, ctx=cpu(0))
            fps = float(vr.get_avg_fps())
            n_video = len(vr)
        except Exception as e:
            print(f"[external] decord failed "
                  f"({type(e).__name__}: {str(e)[:120]}); PyAV fallback")
            import av
            _c = av.open(input_video)
            try:
                _s = _c.streams.video[0]
                fps = float(_s.average_rate)
                n_video = _s.frames
                if not n_video:
                    # Some containers (fragmented mp4 etc.) report 0 frames.
                    # Derive from duration first; last resort, count packets.
                    if _s.duration and _s.time_base:
                        n_video = int(float(_s.duration * _s.time_base) * fps)
                    else:
                        n_video = sum(1 for _ in _c.demux(_s))
            finally:
                _c.close()

        n_depth = depth_low.shape[0]

        target_n = n_video if process_length < 0 else min(process_length, n_video)

        if n_depth != n_video:
            print(f"[external] WARN: depth has {n_depth} frames, video has {n_video}.")
        n = min(n_depth, target_n)
        if n != n_depth:
            depth_low = depth_low[:n]

        depth_up = _bicubic_upsample_to(depth_low, target_h, target_w)
        depth_up = _video_global_normalize(depth_up)
        depth_up = _temporal_smooth(depth_up, self.temporal_sigma)
        vis = _colorize_depth(depth_up)

        return depth_up, vis, fps, n


# ============================================================================
# Factory
# ============================================================================
def make_provider(args) -> DepthProvider:
    """Build the right provider from a SimpleNamespace-like args object.

    Expected attributes (only those relevant to the chosen depth_model
    are actually read):
        depth_model            : 'depthcrafter' | 'dav2' | 'external'
        depth_res              : int                            (depthcrafter)
        depthcrafter_path      : str                            (depthcrafter)
        pre_trained_path       : str                            (depthcrafter)
        dav2_size              : 'small'|'base'|'large'|'giant' (dav2)
        dav2_backend           : 'native'|'hf'                  (dav2)
        dav2_checkpoint        : str | None                     (dav2)
        dav2_input_size        : int   (short-side, 14-multiple)(dav2)
        depth_path             : str                            (external)
        invert_depth           : bool                           (external)
        temporal_sigma         : float                          (dav2 / external)
    """
    dm = getattr(args, "depth_model", "depthcrafter")
    if dm == "depthcrafter":
        return DepthCrafterProvider(
            depth_res=args.depth_res,
            depthcrafter_path=args.depthcrafter_path,
            pre_trained_path=args.pre_trained_path,
        )
    if dm == "dav2":
        return DepthAnythingV2Provider(
            size=getattr(args, "dav2_size", "large"),
            backend=getattr(args, "dav2_backend", "native"),
            checkpoint_path=getattr(args, "dav2_checkpoint", None),
            input_size=getattr(args, "dav2_input_size", 1078),
            temporal_sigma=getattr(args, "temporal_sigma", 1.5),
        )
    if dm == "external":
        if not getattr(args, "depth_path", None):
            raise ValueError("--depth_path is required when --depth_model=external")
        return ExternalDepthProvider(
            depth_path=args.depth_path,
            invert=getattr(args, "invert_depth", False),
            temporal_sigma=getattr(args, "temporal_sigma", 0.0),
        )
    raise ValueError(
        f"Unknown --depth_model={dm!r}. Use one of: depthcrafter, dav2, external"
    )
