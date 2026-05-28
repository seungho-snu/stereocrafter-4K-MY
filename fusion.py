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


def _dump_debug_field(
    field: np.ndarray,
    out_path: str,
    field_type: str,
    amplitude: float = 1.0,
) -> None:
    """Save an intermediate dither-pipeline field as a PNG for inspection.

    The conversion to 8-bit depends on the field's semantic range so that
    visual inspection in any image viewer makes sense without further
    processing:

      'unit'        : float in [0, 1]   -> multiply by 255 (soft mask,
                       edge_weight, zone_f)
      'signed'      : float around 0     -> center 128, scale so that
                       +/- amplitude maps to 0..255 (soft_noise,
                       rgb_noise_2d). Mid-gray = zero noise.
      'binary'      : bool / 0-or-255    -> already a mask; just cast
                       (transition, zone before edge weighting)
      'edge_mag'    : float in [0, ~1]   -> normalize to its own range
                       to make weak edges visible (edge_magnitude is
                       content-dependent)
      'rgb'         : (H,W,3) uint8      -> write as-is (fused_before_noise,
                       fused_final)

    Parameters
    ----------
    field : array. Either 2D (H, W) for the scalar fields above or
        3D (H, W, 3) for 'rgb'.
    out_path : str. Full path to .png file (created if parents exist).
    field_type : str. One of the field_type strings above.
    amplitude : float. Used only by 'signed' to set the +/- mapping.
    """
    if field_type == "unit":
        img = np.clip(field * 255.0, 0, 255).astype(np.uint8)
    elif field_type == "signed":
        scale = (128.0 / max(amplitude, 1e-6))
        img = np.clip(128.0 + field * scale, 0, 255).astype(np.uint8)
    elif field_type == "binary":
        if field.dtype == bool:
            img = (field.astype(np.uint8) * 255)
        else:
            img = (field > 0).astype(np.uint8) * 255
    elif field_type == "edge_mag":
        # Per-frame normalize so weak edges become visible. Pass through
        # zero exactly to mid-black so 'no edge' is visually obvious.
        vmax = float(field.max()) if field.max() > 1e-6 else 1.0
        img = np.clip(field / vmax * 255.0, 0, 255).astype(np.uint8)
    elif field_type == "rgb":
        img = field.astype(np.uint8) if field.dtype != np.uint8 else field
    else:
        raise ValueError(f"unknown field_type {field_type!r}")
    # BGR for cv2.imwrite if it's a 3-channel image; the RGB-input fields
    # in this codebase are stored in RGB order, so flip.
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, img)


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
    debug_dump_prefix: str | None = None,
) -> np.ndarray:
    """
    Feather-blend a splatted frame with an inpainted frame using a soft mask.

    fused = soft_mask * inpaint + (1 - soft_mask) * splat

    See module-level docstring and earlier commit messages for the
    boundary_dither / dither_* documentation. This function is the
    single per-frame entry point used by fuse_video.

    Debug dumping (new):
        If debug_dump_prefix is a non-empty string, the function writes
        eleven PNGs alongside its normal output -- one per intermediate
        step in the dither pipeline. The PNGs are named with the prefix
        plus a step number and label:

          {prefix}_01_soft_raw.png            soft mask before perturbation
          {prefix}_02_transition.png          (0.02 < soft < 0.98) binary
          {prefix}_03_soft_noise.png          Effect-A noise field (signed)
          {prefix}_04_soft_perturbed.png      soft after Effect A
          {prefix}_05_zone_raw.png            dither_region selector (binary)
          {prefix}_06_edge_magnitude.png      Sobel edge map on splat
          {prefix}_07_edge_weight.png         smoothstepped edge -> [0,1]
          {prefix}_08_zone_final.png          zone * edge_weight (final)
          {prefix}_09_rgb_noise.png           Effect-B noise field (signed)
          {prefix}_10_fused_before_noise.png  fused output pre Effect B
          {prefix}_11_fused_final.png         fused output post Effect B

        Step 06/07 are written only when dither_edge_aware=True; the others
        are written unconditionally when boundary_dither=True. When
        boundary_dither=False, steps 01-02 are still written (showing what
        the dither pipeline WOULD have seen) and 11 mirrors the simple
        no-dither fused output; the others are skipped. The PNGs use
        semantically appropriate visualizations:
          unit fields ([0,1])  : grayscale 0..255
          signed fields        : center 128, +/- amplitude -> 0..255
          binary masks         : 0 or 255
          edge magnitude       : per-frame normalized
          RGB outputs          : as-is

        The intent is single-frame inspection (debug_dump_prefix typically
        encodes the frame index in its tail), not per-frame video dump --
        see fuse_video's dither_debug_frame parameter.

    Parameters
    ----------
    splat_frame, inpaint_frame, binary_mask : same as before.
    mask_dilate_size, blur_ksize, blur_sigma, soft_mask_dilate_size :
        Passed through to feather_mask().
    boundary_dither, dither_amount, dither_pattern, dither_region,
    dither_edge_aware, dither_edge_threshold, dither_rng,
    dither_frame_idx : see fuse_video docstring.
    debug_dump_prefix : str or None
        If set, dump eleven intermediate PNGs to {prefix}_{NN}_*.png.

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
    dump = debug_dump_prefix  # short alias

    # Step 01: soft mask before any perturbation. Even with dithering off,
    # this is useful for understanding what the transition band looks like.
    if dump:
        _dump_debug_field(soft, f"{dump}_01_soft_raw.png", "unit")

    # Step 02: transition band selector (independent of dither_region;
    # used by Effect A and by the 'transition' choice of Effect B).
    transition = (soft > 0.02) & (soft < 0.98)
    if dump:
        _dump_debug_field(transition, f"{dump}_02_transition.png", "binary")

    # Effect A: perturb soft mask in the TRANSITION BAND ONLY (regardless
    # of dither_region).
    soft_noise = None  # may be reused as Effect-B field via the same generator
    if boundary_dither and dither_amount > 0:
        if dither_rng is None:
            dither_rng = np.random.default_rng()
        if transition.any():
            soft_amplitude = 0.02 * dither_amount
            soft_noise = _generate_dither_field(
                pattern=dither_pattern,
                height=H, width=W,
                amplitude=soft_amplitude,
                rng=dither_rng,
                frame_idx=dither_frame_idx,
            )
            # Step 03: dump the soft-mask perturbation field (signed, with
            # the soft_amplitude scale for proper visualization).
            if dump:
                _dump_debug_field(soft_noise, f"{dump}_03_soft_noise.png",
                                   "signed", amplitude=soft_amplitude)
            soft = soft + soft_noise * transition.astype(np.float32)
            soft = np.clip(soft, 0.0, 1.0)
            # Step 04: soft mask AFTER perturbation. Diff vs step 01 shows
            # the noise injected into the ramp.
            if dump:
                _dump_debug_field(soft, f"{dump}_04_soft_perturbed.png", "unit")

    soft_b = soft[..., None]
    s = splat_frame.astype(np.float32)
    i = inpaint_frame.astype(np.float32)
    fused = soft_b * i + (1.0 - soft_b) * s

    # Step 10 written here in the no-dither path because Effect B is skipped.
    if dump and not (boundary_dither and dither_amount > 0):
        # In no-dither mode, the "before noise" and "final" are the same
        # frame; write step 11 for symmetry with the dithered path.
        _dump_debug_field(np.clip(fused, 0, 255).astype(np.uint8),
                          f"{dump}_11_fused_final.png", "rgb")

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

        # Step 05: the raw region selector before edge-aware modulation.
        if dump:
            _dump_debug_field(zone, f"{dump}_05_zone_raw.png", "binary")

        if zone.any():
            rgb_noise_2d = _generate_dither_field(
                pattern=dither_pattern,
                height=H, width=W,
                amplitude=float(dither_amount),
                rng=dither_rng,
                frame_idx=dither_frame_idx,
            )
            zone_f = zone.astype(np.float32)

            if dither_edge_aware:
                edge = _compute_edge_magnitude(splat_frame)
                # Step 06: raw edge magnitude (per-frame normalized).
                if dump:
                    _dump_debug_field(edge, f"{dump}_06_edge_magnitude.png",
                                       "edge_mag")
                edge_weight = 1.0 - _smoothstep(
                    dither_edge_threshold * 0.8,
                    dither_edge_threshold * 1.2,
                    edge,
                )
                # Step 07: smoothstepped edge weight (1=flat, 0=edge).
                if dump:
                    _dump_debug_field(edge_weight,
                                       f"{dump}_07_edge_weight.png", "unit")
                zone_f = zone_f * edge_weight

            # Step 08: final zone_f including any edge modulation.
            if dump:
                _dump_debug_field(zone_f, f"{dump}_08_zone_final.png", "unit")

            # Step 09: RGB noise field (signed, scaled to dither_amount).
            if dump:
                _dump_debug_field(rgb_noise_2d, f"{dump}_09_rgb_noise.png",
                                   "signed", amplitude=float(dither_amount))

            # Step 10: fused before Effect B noise application.
            if dump:
                _dump_debug_field(
                    np.clip(fused, 0, 255).astype(np.uint8),
                    f"{dump}_10_fused_before_noise.png", "rgb",
                )

            fused = fused + (rgb_noise_2d * zone_f)[..., None]

    out = np.clip(fused, 0, 255).astype(np.uint8)

    # Step 11: final fused output (always dump when debug is on).
    # In the dither path, this is post Effect B; in the no-dither path,
    # we already wrote step 11 above and skip here.
    if dump and (boundary_dither and dither_amount > 0):
        _dump_debug_field(out, f"{dump}_11_fused_final.png", "rgb")

    return out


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
    dump_dither_debug: bool = False,
    dither_debug_frame: int = 0,
    dither_debug_prefix: str | None = None,
) -> np.ndarray:
    """
    Per-frame feathered fusion over a full video.

    Parameters
    ----------
    splat_video : (N, H, W, 3) uint8
    inpaint_video : (N, H, W, 3) uint8  -- same resolution as splat
    mask_video : (N, H, W) or (N, H, W, 1) uint8/bool  -- same resolution
    mask_dilate_size, blur_ksize, blur_sigma, soft_mask_dilate_size :
        see feather_mask().
    boundary_dither, dither_amount, dither_pattern, dither_region,
    dither_edge_aware, dither_edge_threshold :
        see fuse_splat_and_inpaint() for full descriptions.
    dump_dither_debug : bool
        When True, dump eleven intermediate PNGs for exactly ONE frame
        (selected by dither_debug_frame). Default False.
    dither_debug_frame : int
        Which frame's pipeline to dump. Default 0. Out-of-range values
        are clamped to the valid frame range. Only that frame gets
        PNG dumps; the rest of the video processes normally.
    dither_debug_prefix : str or None
        Path prefix for the dumped PNGs (file names will be
        '{prefix}_NN_*.png'). If None and dump_dither_debug is True,
        defaults to './dither_debug_f{N}' in cwd. Callers typically
        pass an explicit prefix inside the outputs directory.

    Returns
    -------
    (N, H, W, 3) uint8
    """
    assert splat_video.shape[0] == inpaint_video.shape[0] == mask_video.shape[0], (
        f"frame count mismatch: splat={splat_video.shape[0]} "
        f"inpaint={inpaint_video.shape[0]} mask={mask_video.shape[0]}"
    )

    N = splat_video.shape[0]

    # Resolve which frame's pipeline to dump (clamped to valid range).
    debug_target = None
    if dump_dither_debug:
        debug_target = max(0, min(N - 1, int(dither_debug_frame)))
        if dither_debug_prefix is None:
            dither_debug_prefix = f"./dither_debug_f{debug_target}"
        print(f"[fuse_video] dither debug enabled: dumping frame "
              f"{debug_target} to {dither_debug_prefix}_NN_*.png")

    out = np.empty_like(splat_video)
    for t in range(N):
        # Per-frame rng seeded by frame index so 'uniform' noise is
        # deterministic and stable across re-runs while each frame has
        # a different field. 'bayer' ignores rng but uses
        # dither_frame_idx for temporal phase shift.
        rng = np.random.default_rng(seed=t)
        # Debug prefix is set ONLY for the target frame; other frames
        # pass None so the inner function's dump branches are skipped
        # entirely (zero cost on non-target frames).
        dump_prefix = dither_debug_prefix if t == debug_target else None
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
            debug_dump_prefix=dump_prefix,
        )
    return out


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
