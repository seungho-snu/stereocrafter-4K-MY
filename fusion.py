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


def feather_mask(
    binary_mask: np.ndarray,
    dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
) -> np.ndarray:
    """
    Turn a binary hole mask into a soft [0, 1] mask via dilate + Gaussian blur.

    Parameters
    ----------
    binary_mask : np.ndarray
        uint8 or bool, shape (H, W) or (H, W, 1). Nonzero = hole.
    dilate_size : int
        Size of the square dilation kernel. 0 disables dilation. Typical 3-7.
    blur_ksize : int
        Gaussian kernel size. Must be odd. 0 disables blur.
    blur_sigma : float
        Gaussian standard deviation. Controls how wide the blend region is.

    Returns
    -------
    np.ndarray
        float32, shape (H, W), range [0, 1]. 1.0 inside the (dilated) hole,
        0.0 far from any hole, smoothly graded at the boundary.
    """
    if binary_mask.ndim == 3:
        binary_mask = binary_mask[..., 0]
    m = (binary_mask > 0).astype(np.uint8) * 255

    if dilate_size > 0:
        k = np.ones((dilate_size, dilate_size), np.uint8)
        m = cv2.dilate(m, k, iterations=1)

    m_float = m.astype(np.float32) / 255.0

    if blur_ksize > 0 and blur_sigma > 0:
        # ksize must be odd and positive
        k = int(blur_ksize) | 1
        m_float = cv2.GaussianBlur(m_float, (k, k), sigmaX=blur_sigma)

    # Clip to be safe
    m_float = np.clip(m_float, 0.0, 1.0)
    return m_float


def fuse_splat_and_inpaint(
    splat_frame: np.ndarray,
    inpaint_frame: np.ndarray,
    binary_mask: np.ndarray,
    dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
) -> np.ndarray:
    """
    Feather-blend a splatted frame (sharp, has holes) with an inpainted
    frame (smooth, no holes) using a soft hole mask.

    fused = soft_mask * inpaint + (1 - soft_mask) * splat

    Parameters
    ----------
    splat_frame : np.ndarray
        uint8, shape (H, W, 3). Hi-res forward-warp result. Holes can be any
        value (black, gray, whatever the warp kernel filled them with).
    inpaint_frame : np.ndarray
        uint8, shape (H, W, 3). Hole-filled frame (typically from diffusion,
        upsampled to match splat_frame's resolution).
    binary_mask : np.ndarray
        uint8 or bool, shape (H, W) or (H, W, 1). Nonzero = hole.
    dilate_size, blur_ksize, blur_sigma :
        Passed through to feather_mask().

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
        dilate_size=dilate_size,
        blur_ksize=blur_ksize,
        blur_sigma=blur_sigma,
    )  # (H, W), float32, [0, 1]
    soft = soft[..., None]  # (H, W, 1) for broadcasting over RGB

    s = splat_frame.astype(np.float32)
    i = inpaint_frame.astype(np.float32)

    fused = soft * i + (1.0 - soft) * s
    return np.clip(fused, 0, 255).astype(np.uint8)


def fuse_video(
    splat_video: np.ndarray,
    inpaint_video: np.ndarray,
    mask_video: np.ndarray,
    dilate_size: int = 5,
    blur_ksize: int = 21,
    blur_sigma: float = 7.0,
) -> np.ndarray:
    """
    Per-frame feathered fusion over a full video.

    Parameters
    ----------
    splat_video : (N, H, W, 3) uint8
    inpaint_video : (N, H, W, 3) uint8  -- same resolution as splat
    mask_video : (N, H, W) or (N, H, W, 1) uint8/bool  -- same resolution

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
        out[t] = fuse_splat_and_inpaint(
            splat_video[t],
            inpaint_video[t],
            mask_video[t],
            dilate_size=dilate_size,
            blur_ksize=blur_ksize,
            blur_sigma=blur_sigma,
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
