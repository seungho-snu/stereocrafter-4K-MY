"""
Fusion module for hires fusion pipeline.

Combines a high-resolution splatting result (sharp details, has holes)
with a diffusion inpainting result (smooth, no holes) to produce a
high-resolution output that is both sharp and hole-free.

Current baseline: alpha-feathering.
The hole mask is dilated and Gaussian-blurred so that the transition
between the splatted region and the inpainted region is a smooth gradient
rather than a hard step. This removes visible seams at the occlusion
boundary.

Future work (explicitly planned as of 2026-04-21):
    - Frequency-aware blending: inject splatted high-frequency content
      into inpainted result while respecting warp-geometry correspondence.
    - Poisson blending for seamless boundaries.
    - Laplacian pyramid multi-scale blending.
These will be added as alternative strategies selectable via CLI.
"""

from __future__ import annotations
import numpy as np
import cv2


# Bayer 4x4 ordered dithering matrix (Bryce Bayer, 1973). The matrix
# is constructed so that adjacent cells contain values far apart in
# the [0, 15] range; tiling this across an image produces a structured
# spatial pattern that, when used as a per-pixel threshold offset,
# breaks quantization bands without itself reading as obvious noise.
# Bayer outperforms uniform random for static / slow-motion content
# where uncorrelated per-pixel noise can flicker; for fast motion the
# advantage shrinks because temporal averaging by the eye + codec
# blurs both patterns.
_BAYER_4x4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0  # values in [0, 15/16]


def _generate_dither_field(
    pattern: str,
    height: int,
    width: int,
    amplitude: float,
    rng: np.random.Generator,
    frame_idx: int = 0,
) -> np.ndarray:
    """Produce a 2D (H, W) float32 dither field in [-amplitude, +amplitude].

    pattern : 'uniform' or 'bayer'
        'uniform'  -- per-pixel iid uniform noise (existing behavior).
        'bayer'    -- 4x4 ordered Bayer tile with per-frame phase shift.
                      The frame_idx offsets the row and column lookup so
                      the static pattern doesn't sit at the same pixel
                      coordinates from one frame to the next; this is
                      necessary in video because a strictly static
                      Bayer field reads as a fixed texture overlay.
                      The phase shift is small enough (a few pixels)
                      not to disrupt the within-tile structure that
                      gives Bayer its banding-breaking property.

    amplitude : float
        Peak value (the field is centered at zero and bounded by
        +/- amplitude). For RGB output noise this is in 8-bit RGB
        units (e.g. amplitude=2 means +/- 2 of 255); for soft-mask
        perturbation this is in [0, 1] units (caller scales).

    rng : np.random.Generator
        Used directly for 'uniform'. Ignored by 'bayer' (which is
        fully deterministic given frame_idx).

    frame_idx : int
        Used for Bayer phase shift. Pass the loop index from
        fuse_video (or any frame counter). Ignored for 'uniform'.
    """
    if pattern == "uniform":
        return rng.uniform(-amplitude, amplitude,
                           size=(height, width)).astype(np.float32)
    if pattern == "bayer":
        # Per-frame phase shift: rows shift by frame_idx, cols by 3*frame_idx.
        # The 3x asymmetry between row and column shifts prevents the field
        # from cycling at simple resonances (e.g. every 4 frames identical),
        # which would be a visible artifact at low FPS.
        row_idx = (np.arange(height) + frame_idx) % 4
        col_idx = (np.arange(width) + frame_idx * 3) % 4
        # Build the full HxW tile via fancy indexing; the result is a view
        # into _BAYER_4x4 reshaped, then we center and scale to amplitude.
        tile = _BAYER_4x4[row_idx][:, col_idx]
        # Center [0, 15/16] -> [-amplitude, +amplitude]
        # Note: tile range is [0, 0.9375], so (tile - 0.5) is in [-0.5, 0.4375];
        # multiply by 2 to get [-1, 0.875], then by amplitude. This is slightly
        # asymmetric (the top of the range is short by 1/16) but typical
        # implementations accept this; matches the reference shader.
        return ((tile - 0.5) * 2.0 * amplitude).astype(np.float32)
    raise ValueError(f"unknown dither pattern: {pattern!r}. "
                     f"Use 'uniform' or 'bayer'.")


def _compute_edge_magnitude(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel edge magnitude on the luminance channel.

    Uses a Sobel-like 3x3 gradient via cv2.Sobel (faster than the
    4-tap central-difference in the reference shader and produces a
    smoother map at slight expense of locality). Returns a float32
    array in roughly [0, 1+] -- the exact upper bound depends on the
    image content, so callers using a fixed threshold should pick a
    value calibrated to their data (e.g. 0.1 means a 10%-step edge).

    Input : (H, W, 3) uint8 or float32.
    Output: (H, W) float32, edge magnitude.
    """
    if rgb.dtype != np.float32:
        rgb_f = rgb.astype(np.float32) / 255.0
    else:
        rgb_f = rgb
    # Rec.709 luminance weights
    lum = 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]
    dx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(dx * dx + dy * dy)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """GLSL smoothstep: smooth 0->1 transition between edge0 and edge1."""
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-10), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def feather_mask(
    binary_mask: np.ndarray,
    mask_dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    soft_mask_dilate_size: int = 0,
) -> np.ndarray:
    """
    Turn a binary hole mask into a soft [0, 1] mask via dilate + Gaussian blur
    (+ optional post-blur dilation of the float soft mask).

    Pipeline:
        binary_mask
          -> cv2.dilate (binary, if mask_dilate_size > 0)    # expands hole pre-blur
          -> cv2.GaussianBlur (soft ramp)
          -> cv2.dilate (float, if soft_mask_dilate_size > 0)  # expands the
             final fusion weight AFTER blur, pushing the "100% inpaint"
             plateau outward by ceil(k/2) px while preserving the blur ramp's
             slope (the ramp is simply translated outward).
          -> clip to [0, 1]

    Parameters
    ----------
    binary_mask : np.ndarray
        uint8 or bool, shape (H, W) or (H, W, 1). Nonzero = hole.
    mask_dilate_size : int
        Size of the square dilation kernel applied to the BINARY mask before
        blurring. 0 disables. Typical 3-7. Does not encode into the output
        filename -- it's a per-run blend tuning knob.
    blur_ksize : int
        Gaussian kernel size. Must be odd. 0 disables blur.
    blur_sigma : float
        Gaussian standard deviation. Controls how wide the blend ramp is.
    soft_mask_dilate_size : int
        Size of the grayscale max-filter kernel applied to the FLOAT soft
        mask (the fusion weight itself) AFTER the Gaussian blur. 0 disables.
        Typical values at 4K: 5, 11, 21. Unlike mask_dilate_size, this is a
        "mask identity" knob -- it encodes into the filename suffix as
        `sd{N}` so runs with different values produce separate files.

    Returns
    -------
    np.ndarray
        float32, shape (H, W), range [0, 1]. 1.0 inside the (dilated) hole,
        0.0 far from any hole, smoothly graded at the boundary.
    """
    if binary_mask.ndim == 3:
        binary_mask = binary_mask[..., 0]
    m = (binary_mask > 0).astype(np.uint8) * 255

    if mask_dilate_size > 0:
        k = np.ones((mask_dilate_size, mask_dilate_size), np.uint8)
        m = cv2.dilate(m, k, iterations=1)

    m_float = m.astype(np.float32) / 255.0

    if blur_ksize > 0 and blur_sigma > 0:
        # ksize must be odd and positive
        k = int(blur_ksize) | 1
        m_float = cv2.GaussianBlur(m_float, (k, k), sigmaX=blur_sigma)

    # Post-blur dilation of the FLOAT soft mask (the fusion weight).
    # cv2.dilate on float32 performs a grayscale max filter, which
    # preserves the blur ramp's slope and simply translates it outward.
    if soft_mask_dilate_size and soft_mask_dilate_size > 0:
        k = int(soft_mask_dilate_size) | 1  # force odd
        kernel = np.ones((k, k), np.uint8)
        m_float = cv2.dilate(m_float, kernel, iterations=1)

    # Clip to be safe
    m_float = np.clip(m_float, 0.0, 1.0)
    return m_float




def fuse_splat_and_inpaint(
    splat_frame: np.ndarray,
    inpaint_frame: np.ndarray,
    binary_mask: np.ndarray,
    mask_dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    soft_mask_dilate_size: int = 0,
    boundary_dither: bool = False,
    dither_amount: int = 2,
    dither_pattern: str = "uniform",
    dither_region: str = "transition",
    dither_edge_aware: bool = False,
    dither_edge_threshold: float = 0.1,
    dither_rng: np.random.Generator | None = None,
    dither_frame_idx: int = 0,
) -> np.ndarray:
    """
    Feather-blend a splatted frame with an inpainted frame using a soft mask.

    fused = soft_mask * inpaint + (1 - soft_mask) * splat

    Boundary dithering (boundary_dither=True) addresses residual visible
    seams and yuv420p chroma quantization banding. Two effects combine:

      A. Soft-mask perturbation: noise added to the soft weight in the
         transition band only (not affected by dither_region). Breaks
         the iso-line contour. Amplitude ~0.02 * dither_amount.

      B. Post-fusion RGB noise: noise added to the fused output. WHERE
         depends on dither_region:
           'transition' : ramp only (0.02 < soft < 0.98). Pre-extension
                          behavior. Targets the seam itself.
           'hole'       : ramp + plateau (soft > 0.02). Also targets
                          chroma banding in the inpaint plateau. Splat
                          region untouched.
           'global'     : full frame. Touches original splat content;
                          use sparingly.
         Amplitude ~dither_amount RGB units per channel.

    Pattern (dither_pattern):
        'uniform' : per-pixel iid uniform random. Suited to fast motion.
        'bayer'   : 4x4 Bayer ordered pattern with per-frame phase shift.
                    Structured spatial pattern; more effective on slow /
                    static content. Same cost as uniform.

    Edge preservation (dither_edge_aware):
        When True, suppresses dithering at strong edges via a Sobel-based
        edge map on the splat, smoothstepped through dither_edge_threshold.
        Useful when dither_region is 'hole' or 'global' and visible noise
        on sharp inpaint detail is a concern. ~30ms extra per 4K frame.

    Parameters
    ----------
    splat_frame, inpaint_frame, binary_mask : same as before.
    mask_dilate_size, blur_ksize, blur_sigma, soft_mask_dilate_size :
        Passed through to feather_mask().
    boundary_dither : bool
        Master switch. Default False.
    dither_amount : int
        Strength knob. 0 disables. Default 2.
    dither_pattern : str
        'uniform' (default) or 'bayer'.
    dither_region : str
        'transition' (default), 'hole', or 'global'.
    dither_edge_aware : bool
        Default False.
    dither_edge_threshold : float
        Sobel gradient threshold for edge-aware suppression. Default 0.1.
    dither_rng : np.random.Generator or None
        Random source for 'uniform'. Seeded externally for reproducibility.
        Ignored by 'bayer' (fully deterministic).
    dither_frame_idx : int
        Used for Bayer per-frame phase shift. fuse_video supplies this.

    Returns
    -------
    np.ndarray
        uint8, shape (H, W, 3). Fused output.
    """
    assert splat_frame.shape[:2] == inpaint_frame.shape[:2] == binary_mask.shape[:2], (
        f"shape mismatch: splat={splat_frame.shape} "
        f"inpaint={inpaint_frame.shape} mask={binary_mask.shape}"
    )

    soft = feather_mask(
        binary_mask,
        mask_dilate_size=mask_dilate_size,
        blur_ksize=blur_ksize,
        blur_sigma=blur_sigma,
        soft_mask_dilate_size=soft_mask_dilate_size,
    )  # (H, W), float32, [0, 1]

    H, W = soft.shape

    # Effect A: perturb soft mask in the TRANSITION BAND ONLY (independent
    # of dither_region -- outside the ramp the soft mask is 0 or 1 and
    # perturbing those is a no-op for the fused output).
    if boundary_dither and dither_amount > 0:
        transition = (soft > 0.02) & (soft < 0.98)
        if dither_rng is None:
            dither_rng = np.random.default_rng()
        if transition.any():
            soft_noise = _generate_dither_field(
                pattern=dither_pattern,
                height=H, width=W,
                amplitude=0.02 * dither_amount,
                rng=dither_rng,
                frame_idx=dither_frame_idx,
            )
            soft = soft + soft_noise * transition.astype(np.float32)
            soft = np.clip(soft, 0.0, 1.0)

    soft_b = soft[..., None]
    s = splat_frame.astype(np.float32)
    i = inpaint_frame.astype(np.float32)
    fused = soft_b * i + (1.0 - soft_b) * s

    # Effect B: post-fusion RGB noise. Region depends on dither_region.
    if boundary_dither and dither_amount > 0:
        if dither_region == "transition":
            zone = (soft > 0.02) & (soft < 0.98)
        elif dither_region == "hole":
            zone = soft > 0.02
        elif dither_region == "global":
            zone = np.ones((H, W), dtype=bool)
        else:
            raise ValueError(f"unknown dither_region: {dither_region!r}. "
                             f"Use 'transition', 'hole', or 'global'.")

        if zone.any():
            # Build a single 2D dither field and broadcast to RGB.
            # Using the same field across R, G, B keeps the noise as
            # luminance variation rather than chroma speckle, which
            # the eye is much more forgiving of on flat content.
            rgb_noise_2d = _generate_dither_field(
                pattern=dither_pattern,
                height=H, width=W,
                amplitude=float(dither_amount),
                rng=dither_rng,
                frame_idx=dither_frame_idx,
            )
            zone_f = zone.astype(np.float32)

            # Edge-aware modulation: edge_weight in [0, 1]. 1 = flat
            # (full dither), 0 = strong edge (suppressed). Computed
            # from splat (the GT-like reference; avoids self-reference
            # feedback from the building fused output).
            if dither_edge_aware:
                edge = _compute_edge_magnitude(splat_frame)
                edge_weight = 1.0 - _smoothstep(
                    dither_edge_threshold * 0.8,
                    dither_edge_threshold * 1.2,
                    edge,
                )
                zone_f = zone_f * edge_weight

            fused = fused + (rgb_noise_2d * zone_f)[..., None]

    return np.clip(fused, 0, 255).astype(np.uint8)



def fuse_video(
    splat_video: np.ndarray,
    inpaint_video: np.ndarray,
    mask_video: np.ndarray,
    mask_dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
    soft_mask_dilate_size: int = 0,
    boundary_dither: bool = False,
    dither_amount: int = 2,
    dither_pattern: str = "uniform",
    dither_region: str = "transition",
    dither_edge_aware: bool = False,
    dither_edge_threshold: float = 0.1,
) -> np.ndarray:
    """
    Per-frame feathered fusion over a full video.

    Parameters
    ----------
    splat_video : (N, H, W, 3) uint8
    inpaint_video : (N, H, W, 3) uint8  -- same resolution as splat
    mask_video : (N, H, W) or (N, H, W, 1) uint8/bool  -- same resolution
    soft_mask_dilate_size : int -- see feather_mask()
    boundary_dither, dither_amount, dither_pattern, dither_region,
    dither_edge_aware, dither_edge_threshold :
        see fuse_splat_and_inpaint() for full descriptions.

    Returns
    -------
    (N, H, W, 3) uint8
    """
    assert splat_video.shape[0] == inpaint_video.shape[0] == mask_video.shape[0], (
        f"frame count mismatch: splat={splat_video.shape[0]} "
        f"inpaint={inpaint_video.shape[0]} mask={mask_video.shape[0]}"
    )

    N = splat_video.shape[0]
    out = np.empty_like(splat_video)
    for t in range(N):
        # Per-frame rng seeded by frame index so the 'uniform' noise pattern
        # is deterministic and stable across re-runs while each frame has a
        # different field (avoids a constant pattern that would itself be
        # visible as a temporal artifact). 'bayer' ignores rng but uses
        # dither_frame_idx for the same temporal-decorrelation purpose.
        rng = np.random.default_rng(seed=t)
        out[t] = fuse_splat_and_inpaint(
            splat_video[t],
            inpaint_video[t],
            mask_video[t],
            mask_dilate_size=mask_dilate_size,
            blur_ksize=blur_ksize,
            blur_sigma=blur_sigma,
            soft_mask_dilate_size=soft_mask_dilate_size,
            boundary_dither=boundary_dither,
            dither_amount=dither_amount,
            dither_pattern=dither_pattern,
            dither_region=dither_region,
            dither_edge_aware=dither_edge_aware,
            dither_edge_threshold=dither_edge_threshold,
            dither_rng=rng,
            dither_frame_idx=t,
        )
    return out


# =============================================================================
# Self-test: python fusion.py
# =============================================================================
def _self_test():
    """
    Quick synthetic test: 512x512 image with a 100x100 "hole" in the center.
    - splat: red image, hole = black
    - inpaint: blue image, no hole
    Expected: fused output should be red with a blue region in the center,
    transitioning smoothly at the boundary (not a sharp step).
    """
    H, W = 512, 512
    splat = np.zeros((H, W, 3), np.uint8)
    splat[..., 2] = 255  # red (BGR)

    inpaint = np.zeros((H, W, 3), np.uint8)
    inpaint[..., 0] = 255  # blue (BGR)

    mask = np.zeros((H, W), np.uint8)
    mask[200:300, 200:300] = 255  # hole in the center

    # Splat fills hole with black (typical ForwardWarp behavior)
    splat[200:300, 200:300] = 0

    fused = fuse_splat_and_inpaint(splat, inpaint, mask)

    # Check: center should be inpaint (blue), far from hole should be splat (red)
    assert fused[250, 250, 0] > 200, "center should be mostly blue (inpaint)"
    assert fused[50, 50, 2] > 200, "corner should be mostly red (splat)"

    # Check gradient: at boundary, neither channel should be fully saturated
    # The dilated+blurred mask should produce a soft transition
    row = fused[250, :, 0]  # blue channel along a row through the hole
    # Before hole: low blue (red area)
    # Near hole boundary: increasing blue
    # Inside hole: high blue
    assert row[50] < 50, "far from hole: should be red (low blue)"
    assert row[250] > 200, "inside hole: should be blue (high blue)"
    # Boundary transition
    assert row[195] > row[190], "blue should increase as we approach the hole"

    print("fusion.py self-test PASSED")
    print(f"  splat center pixel: {splat[250, 250].tolist()}")
    print(f"  inpaint center pixel: {inpaint[250, 250].tolist()}")
    print(f"  fused center pixel: {fused[250, 250].tolist()}")
    print(f"  fused boundary pixel: {fused[250, 195].tolist()}")
    print(f"  fused far pixel: {fused[50, 50].tolist()}")


if __name__ == "__main__":
    _self_test()
