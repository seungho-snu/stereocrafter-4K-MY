# Stereo Depth Control

This document is the reference for how `stereocrafter-4K` converts monocular depth into per-pixel horizontal disparity, and how the three CLI knobs (`--max_disp`, `--zero_depth`, `--scale_factor`) shape the stereoscopic effect. It also clarifies the internal sign convention vs. the academic stereo display convention, which often causes confusion.

## Contents

- [Formula and units](#formula-and-units)
- [What `d` is, and what its range means](#what-d-is-and-what-its-range-means)
- [The three knobs](#the-three-knobs)
- [Sign convention: this code vs. academic convention](#sign-convention-this-code-vs-academic-convention)
- [Defaults: history and rationale](#defaults-history-and-rationale)
- [Tuning recipes](#tuning-recipes)
- [Limitations](#limitations)

---

## Formula and units

Stage 1-2 maps normalized monocular depth `d` to per-pixel horizontal disparity using:

```
disp = (d − zero_depth) × scale_factor × max_disp
```

Implemented identically in `stage12_depth_splat.py::_run_splat_4k()` (DepthCrafter path) and `stage12_depth_v2.py::_run_splat_4k()` (multi-source path).

| Symbol | Range | Units |
|---|---|---|
| `d` | `[0, 1]` | dimensionless (normalized inverse-depth) |
| `zero_depth` | user-set, meaningful in roughly `[-1, 1]` | dimensionless (same space as `d`) |
| `scale_factor` | user-set, meaningful in roughly `[0.5, 3]` | dimensionless gain |
| `max_disp` | user-set, typically `10–40` | **4K pixels** |
| `disp` | `(d − zero_depth) × scale_factor × max_disp` | **4K pixels** |

Only `max_disp` carries a pixel unit. The product `scale_factor × max_disp` determines the disparity scale; the difference `(d − zero_depth)` selects where each pixel falls on that scale.

---

## What `d` is, and what its range means

`d` is the depth video at this point in the pipeline — but normalized, sign-corrected, and dimensionless. It is **not metric depth** and **not in pixels**.

The pipeline produces `d` as follows:

1. The depth provider (DepthCrafter / Depth Anything V2 / external) outputs a per-frame depth or inverse-depth map.
2. `depth_providers.py` ensures a consistent sign convention: **closer pixels have larger values**. External metric-depth sources (e.g., Depth Pro) get flipped via `--invert_depth`.
3. The whole video's depth array is min-max normalized to `[0, 1]`.

After this:

| Value of `d` | Meaning |
|---|---|
| `d = 0` | The single farthest pixel in the entire video |
| `d = 0.5` | Midpoint of the *normalized inverse-depth* range — **not** the metric-depth midpoint |
| `d = 1` | The single closest pixel in the entire video |

### `d = 0.5` is not "halfway in metric depth"

Because the underlying signal is inverse-depth (`∝ 1/Z`), the relationship between `d` and metric depth `Z` is hyperbolic, not linear. For a scene whose metric range is `[Z_min, Z_max]`:

```
d = (1/Z − 1/Z_max) / (1/Z_min − 1/Z_max)
```

Example: a scene where `Z ∈ [1m, 100m]`:

| `d` | metric `Z` |
|---:|---:|
| `0.00` | 100 m (farthest) |
| `0.25` | 4 m |
| `0.50` | 2 m |
| `0.75` | ~1.33 m |
| `1.00` | 1 m (closest) |

`d = 0.5` corresponds to `Z = 2m` — close to the camera, not at any sense of "metric midpoint". This non-linearity is the dominant reason that the legacy convergence at `zero_depth = 0.5` pushed most of a typical frame behind the screen: most pixels in general video have `d` much less than 0.5 because the background dominates.

### Why the histogram is skewed in typical video

A frame's pixel count concentrated at small `d` (= far metric depth) is the norm, not the exception:

- Outdoor scenes: sky and distant terrain fill large portions of the frame.
- Indoor scenes with depth-of-field: walls or background.
- Documentary / news / general content: subjects occupy a small fraction of the frame, background occupies the rest.

For a typical frame the histogram looks roughly like:

| `d` band | typical pixel fraction |
|---|---:|
| `[0.0, 0.2]` | 40–60% (far background) |
| `[0.2, 0.5]` | 25–40% (mid-ground) |
| `[0.5, 0.8]` | 5–20% (main subjects) |
| `[0.8, 1.0]` | <5% (foreground edges, close objects) |

This is why the choice of `zero_depth` matters so much: it interacts with this skewed histogram and decides what fraction of the frame ends up at pop-out vs. push-back.

---

## The three knobs

### `--max_disp` (default `20.0`)

The disparity scale in 4K pixels. At the current default (`zero_depth=0, scale_factor=1`), disparity output is bounded by `[0, max_disp]`, so `max_disp` literally is the maximum number of pixels of horizontal shift any pixel will receive. Raising `max_disp` directly increases the depth volume of the 3D effect.

### `--zero_depth` (default `0.0`)

The value of `d` that maps to zero disparity — i.e., the depth value that will sit at the screen plane. Pixels with `d > zero_depth` get positive disparity (pop-out in this code's convention); pixels with `d < zero_depth` get negative disparity (push-back).

At default `zero_depth = 0`, the farthest pixel sits at the screen plane and everything else pops out. Raising `zero_depth` moves the screen plane forward in the inverse-depth space, which means background pixels go behind the screen.

`zero_depth` controls **where the screen plane is**, not how strong the 3D effect is. The perceived 3D depth (relative disparity between foreground and background) depends on `scale_factor × max_disp`, not on `zero_depth`.

### `--scale_factor` (default `1.0`)

Multiplicative gain on `(d − zero_depth)`. Functionally redundant with `max_disp` because the formula factors as:

```
disp = (d − zero_depth) × (scale_factor × max_disp)
```

Only the **product** `scale_factor × max_disp` affects the disparity values. The three knobs `--max_disp 30 --scale_factor 1.0`, `--max_disp 20 --scale_factor 1.5`, and `--max_disp 15 --scale_factor 2.0` produce byte-identical disparity fields. They differ only in filename suffix, so sweeps can keep them as separate runs without clobbering.

`scale_factor` is exposed mainly to (a) reproduce the legacy `(d × 2 − 1) × max_disp` formula explicitly, and (b) adjust spread independently if you've shifted `zero_depth` and don't want to rename your `max_disp` convention. For everyday tuning, **leave `scale_factor` at its default and use `max_disp` as the intensity knob**.

---

## Sign convention: this code vs. academic convention

This is the most common source of confusion. The two conventions disagree on which sign means pop-out.

### Academic / display convention

Disparity on the display is defined as `display_parallax = x_R − x_L`, where `x_R` and `x_L` are the same-point pixel positions in the right and left views.

| Situation | `x_R − x_L` | Term | Eyes |
|---|:---:|---|---|
| Behind screen (push-back) | **positive** | "uncrossed disparity" | Eyes diverge |
| At screen plane | 0 | zero parallax | Natural |
| In front of screen (pop-out) | **negative** | "crossed disparity" | Eyes converge |

This is the convention used in most stereo vision textbooks and SMPTE/3D-display literature.

### This code's internal `disp` variable

`_ForwardWarpStereo.forward(im, disp)` in `stage12_depth_splat.py` uses `disp` as a magnitude that controls forward-warp flow:

```python
flow = -disp.squeeze(1)        # x-axis flow = -disp
```

Right-view synthesis from the left view:

| Situation | flow direction needed | resulting `disp` sign |
|---|---|:---:|
| Pop-out (closer point) | shifts left in right view | flow_x < 0 → **disp > 0** |
| At screen plane | no shift | disp = 0 |
| Push-back (farther point) | shifts right in right view | flow_x > 0 → **disp < 0** |

### Mapping between the two

| Concept | Academic `display_parallax` | This code's `disp` |
|---|:---:|:---:|
| Push-back (behind screen) | **+** | **−** |
| Screen plane | 0 | 0 |
| Pop-out (in front of screen) | **−** | **+** |

The two are sign-flipped. The code's convention is convenient for implementation because larger `disp` means more pop-out, which matches the inverse-depth sign of `d` (larger `d` = closer = more pop-out). The downside is the conflict with textbook convention.

### When you read documentation or papers

- If a paper says "pop-out is negative disparity" — academic convention.
- If this codebase says "pop-out is positive disparity" — internal `disp` variable.
- Both can be correct simultaneously. They refer to different quantities (display parallax vs. forward-warp magnitude).

The mental model that works for this codebase:

> `d` large → pixel is close → `disp` large positive → pixel pops out of the screen.

That single rule is sufficient for using the codebase. When reading external stereo literature, mentally flip the sign of `disp`.

---

## Defaults: history and rationale

### Two versions of the default

| Era | `zero_depth` | `scale_factor` | Formula |
|---|---:|---:|---|
| Pre-2026-05 (legacy) | `0.5` | `2.0` | `disp = (d × 2 − 1) × max_disp`, range `[−max_disp, +max_disp]` |
| Current (since `feat/zd0-sf1-defaults` merge) | `0.0` | `1.0` | `disp = d × max_disp`, range `[0, max_disp]` |

### Why the change

The legacy formula placed the screen plane at the inverse-depth midpoint (`d = 0.5`). Combined with the typical inverse-depth histogram skew (most pixels have `d < 0.5`), this meant that 70–85% of pixels in general video ended up at push-back, with very few at pop-out. The visual result was a scene that mostly receded into the display, with only the closest foreground objects coming forward — the opposite of the popular "pop-out 3D" impression.

The new default sets the screen plane at the farthest point in the video (`d = 0`). With this:

- The farthest pixels sit at the screen plane (visually anchored).
- All other pixels pop out, with intensity proportional to `d`.
- `max_disp` retains its literal cap meaning (no pixel's disparity exceeds `max_disp`).

This is closer to the convention used in theatrical 3D releases, where the background tends to anchor at or behind the screen plane and foreground subjects come forward.

### Reproducing the legacy formula

If you need the legacy symmetric mapping for comparison or for content that already has its background depth at mid-range:

```bash
bash run_hires_fusion.sh video.mp4 --zero_depth 0.5 --scale_factor 2.0
```

Suffix: `_zd50_sf2`. Result is bit-identical to what the pre-change pipeline produced with no explicit flags.

### Cache ambiguity warning

Files that were saved **without any suffix** under the old defaults are ambiguous now: the same filename produced by the new defaults has a different disparity formula. If you have a mixed cache, either:

- Wipe `outputs_hires_fusion/` and re-render with the new defaults, or
- Archive the old files: `mv outputs_hires_fusion outputs_legacy_zd50_sf2`.

Suffixed files (`_zd30`, `_md30`, etc.) keep their identity and are unaffected.

---

## Tuning recipes

### Default — pure pop-out

```bash
bash run_hires_fusion.sh video.mp4
```

Output: `video_final_sbs_halfwidth.mp4`. Everything from screen plane forward. Good general starting point.

### Stronger pop-out

Two independent levers, both useful:

```bash
# (a) Increase the depth-volume scale (perceptually deeper 3D)
bash run_hires_fusion.sh video.mp4 --max_disp 30
# → ..._md30.mp4

# (b) Push the screen plane forward (everything comes more out of screen)
bash run_hires_fusion.sh video.mp4 --zero_depth -0.2
# → ..._zd-20.mp4

# (c) Both
bash run_hires_fusion.sh video.mp4 --max_disp 30 --zero_depth -0.1
# → ..._md30_zd-10.mp4
```

(a) and (b) are perceptually different. (a) widens the depth spread (more contrast between near and far). (b) translates everything closer to the viewer without changing the spread. For dramatic but comfortable effect, prefer (a). Use (b) sparingly (see [Limitations](#limitations)).

### Some push-back on background

```bash
bash run_hires_fusion.sh video.mp4 --zero_depth 0.2
# → ..._zd20.mp4
```

Far pixels (`d < 0.2`) go behind the screen, near pixels still pop out. Useful when the content has a clear background that benefits from spatial anchoring behind the display.

### Legacy symmetric mapping

```bash
bash run_hires_fusion.sh video.mp4 --zero_depth 0.5 --scale_factor 2.0
# → ..._zd50_sf2.mp4
```

For A/B comparison with the pre-change pipeline.

### Sweep workflow

A sweep over `--zero_depth` produces auto-named files that coexist in the same output directory:

```bash
for zd in 0.0 -0.1 -0.2 0.2 0.5; do
  bash run_hires_fusion.sh video.mp4 --zero_depth $zd
done
```

Each value of `zero_depth` requires Stage 1-2 (4K warp) to rerun, because the disparity field is different. Stage 3 (inpainting) and Stage 4-6 (fusion) also rerun (their inputs differ). `--max_disp` and `--scale_factor` sweeps work the same way.

---

## Limitations

### `d` is relative, not metric

DepthCrafter and Depth Anything V2 both output **relative** inverse-depth. The absolute scale (real-world meters) is unknown. Min-max normalization further compresses or stretches the apparent depth range depending on outliers — a single very close pixel anywhere in the video can change the entire mapping. Practical implications:

- The same `max_disp = 20` produces different perceived 3D intensity for different videos.
- The same `zero_depth = 0.3` puts the screen plane at different metric depths for different videos.
- Cross-video consistency cannot be guaranteed from CLI knobs alone.

For stereo geometry that matches a specific physical baseline / focal length (e.g., AR/VR content, measurement), a metric depth source (e.g., Depth Pro) plus an explicit `(baseline × focal) / Z` scaling is needed. Not implemented in the current pipeline.

### Frame violation

Negative `zero_depth` (everything popping out) interacts badly with screen edges. An object that is supposed to be in front of the screen but is partially clipped by the frame creates a depth-cue conflict: the frame appears to occlude an object that should be in front of it. This is well-documented in 3D cinematography and is the main reason theatrical 3D releases tend to keep the screen plane near the background.

The pipeline does not currently apply edge falloff or floating-window correction. If you push `zero_depth` aggressively negative, expect this artifact at the left/right edges.

### Vergence fatigue

Extended viewing of content with a large fraction of pixels in either strong pop-out or strong push-back causes accommodation-vergence conflict and fatigue. Conservative bounds for sustained viewing:

| Use case | Recommended bound |
|---|---|
| Casual short clips | `−0.3 ≤ zero_depth ≤ 0.5`, `max_disp ≤ 30` |
| Long-form viewing | `0 ≤ zero_depth ≤ 0.3`, `max_disp ≤ 20` |
| AR/VR or always-on | individually tuned to display geometry |

### Static convergence

The current implementation uses a single fixed `zero_depth` for the whole video. Real cinematographic 3D adjusts convergence per shot or even per frame based on subject distance, saliency, and edge layout. Per-shot adaptive convergence is a natural extension but is not implemented here.

---

## Related documents

- [`SUFFIX_ENCODING.md`](SUFFIX_ENCODING.md) — how non-default parameter values are encoded into output filenames, the inverse mapping table for `zd{N}` and `sf{N}`, and the general suffix rules.
- [`PARAMETER_TUNING.md`](PARAMETER_TUNING.md) — workflow for tuning parameters across the four stages (depth, splat, inpaint, fusion), and which stages need to be rerun when a given parameter changes.
- [`../README.md`](../README.md) — overall pipeline overview and Stage 1-2 / Stage 3 / Stage 4-6 documentation.
