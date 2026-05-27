# Suffix Encoding

Non-default parameter values are automatically encoded into the output filename so that runs with different parameters can coexist in the same `--save_dir` without overwriting each other.

This document is the reference for what gets encoded, how, and how to read filenames back.

## Contents

- [Design rules](#design-rules)
- [Per-parameter encoding](#per-parameter-encoding)
- [Worked examples](#worked-examples)
- [Reading a filename](#reading-a-filename)
- [Full mode (`--full_param_names True`)](#full-mode---full_param_names-true)
- [How it is implemented](#how-it-is-implemented)

---

## Design rules

1. **Non-default values only.** A parameter at its default value contributes nothing to the suffix. This keeps the common case clean (`video_final_sbs_halfwidth.mp4`) and reuses any existing legacy filenames.
2. **One bit per parameter.** Each parameter has a fixed two-letter code (`md`, `zd`, `sf`, `dr`, etc.) followed by a compact integer or float.
3. **Order is fixed.** The order of bits in the suffix is fixed by `build_param_suffix()` regardless of which parameters were overridden, so the same parameter set always produces the same suffix.
4. **No dots when possible.** Values that are commonly decimal (`zero_depth`, `blur_sigma`) are encoded as integers via simple transformations (×100 for `zero_depth`). This avoids filename oddities and keeps shell globbing simple.
5. **Backwards compatible.** Adding a new parameter must not change the suffix for existing files — new params must be keyword-only with a default that produces an empty bit. (`zd`/`sf` are the reference example.)

---

## Per-parameter encoding

| Code | CLI flag | Default | Encoding rule | Examples |
|---|---|---:|---|---|
| `dm{name}` | `--depth_model`, `--dav2_size`, `--depth_path` | `depthcrafter` | DepthCrafter → empty. `dav2` + size letter (`s`/`b`/`l`/`g`). `external` → sanitized filename stem. | `dmdav2l`, `dmext_my_depth_001` |
| `md{N}` | `--max_disp` | `20.0` | Integer if whole, else float. | `md30`, `md22.5` |
| `zd{N}` | `--zero_depth` | `0.0` | `round(value × 100)` as integer. | `zd30` (= 0.3), `zd-20` (= -0.2), `zd50` (= 0.5) |
| `sf{N}` | `--scale_factor` | `1.0` | Integer if whole, else float. | `sf2`, `sf1.5` |
| `dr{N}` | `--depth_res` | `1920` | Integer. **DepthCrafter only** (long-side target, 64-multiple snap). Ignored when `--depth_model dav2` or `external`. | `dr1024`, `dr2560` |
| `up{3}` | `--upscale_method` | `bicubic` | First 3 letters. | `upbic`, `upbil`, `uplan` |
| `tn{N}` | `--tile_num` | `2` | Integer. | `tn3` |
| `dd{N}` | `--depth_dilate_size` | `0` (off) | Integer kernel size. | `dd7` |
| `pd{N}` | `--mask_dilate_size` | `5` | Integer kernel size, **pre**-blur **d**ilate. Includes `pd0`. | `pd5`, `pd0`, `pd9` |
| `bk{N}` | `--blur_ksize` | `21` | Integer kernel size. | `bk31` |
| `bs{N}` | `--blur_sigma` | `7.0` | Integer if whole, else float. | `bs10`, `bs7.5` |
| `sd{N}` | `--soft_mask_dilate_size` | `0` (off) | Integer kernel size, **s**oft-mask **d**ilate. | `sd5` |
| `cm` | `--color_match True --color_match_method mean` | (off — explicit opt-in) | Presence-only flag, no number. **c**olor **m**atch, mean method. | `cm` |
| `cmms` | `--color_match True --color_match_method meanstd` | **default** | Reinhard mean+std transfer. **Default method** when `--color_match True` (which itself is default) and no `--color_match_method` is given. | `cmms` |
| `cmb` | `--color_match True --color_match_method boundary` | (off — explicit opt-in) | Per-hole ring-based local correction. | `cmb` |
| `cmp` | `--color_match True --color_match_method poisson` | (off — DEPRECATED) | `cv2.seamlessClone` per hole. **DEPRECATED** May 2026 due to per-frame fallback-branch toggling causing visible temporal flicker. Passing `poisson` now redirects to `meanstd` and the suffix becomes `cmms`. The `cmp` code is retained only to match pre-existing legacy files in users' output directories. | `cmp` |
| `dth{N}` | `--boundary_dither True --dither_amount N` | (off) | Per-pixel uniform random noise on the soft mask transition band and the fused RGB output (default pattern, default region). Per-frame deterministic seed. | `dth2`, `dth4` |
| `dthb{N}` | `--dither_pattern bayer` | (uniform) | Bayer 4x4 ordered dithering with per-frame phase shift. Replaces the `dth` prefix with `dthb`. | `dthb2`, `dthb4` |
| `dth{N}h` / `dthb{N}h` | `--dither_region hole` | (transition) | Region modifier: post-fusion RGB noise applied to the entire hole (transition band + plateau), but not to the splat region. | `dth2h`, `dthb4h` |
| `dth{N}g` / `dthb{N}g` | `--dither_region global` | (transition) | Region modifier: post-fusion RGB noise applied to the whole frame, including the splat region. | `dth2g`, `dthb4g` |
| `dth{N}e` / `dthb{N}e` | `--dither_edge_aware True` | (off) | Edge-aware modifier: Sobel-based edge map on the splat suppresses dithering at strong edges via smoothstep around `--dither_edge_threshold`. | `dth2e`, `dthb4he` |

Default values are checked against the constants in `hires_utils.build_param_suffix()` / `build_param_suffix_v2()`.

### Parameters NOT encoded (cache-collision risk)

A few parameters affect output but are not currently encoded in the suffix. Sweeping over them in the same output directory will produce filenames that collide, and `--skip_existing True` (the default) will then reuse stale results.

| Parameter | Affects | Reason it's not encoded | Mitigation |
|---|---|---|---|
| `--dav2_input_size` | DAv2 depth output resolution | DAv2 backend was added after the suffix scheme was finalized; not yet wired through `build_param_suffix_v2`. | Use a different `--save_dir` per sweep value, or pass `--full_param_names True` (which currently still won't emit a `dav2_input_size` bit — manual save-dir separation is the only reliable option for now), or delete `outputs_hires_fusion/<stem>_stage*_dmdav2l*.mp4` between runs. |
| `--temporal_sigma` | DAv2 / external smoothing | Same — added with DAv2 dispatch. | Same. |
| `--dav2_backend` | DAv2 inference path (`native` vs `hf`) | Same. | Same. |
| `--dav2_checkpoint` | DAv2 weights path | Path strings don't fit the short suffix convention. | Same. |

The depth-model identity itself IS encoded via the `dm{...}` prefix from `build_param_suffix_v2` (e.g. `_dmdav2l` for DAv2-large), so switching `--depth_model` does not collide. The risk is only when staying on DAv2 and changing one of its sub-parameters.

---

## Worked examples

### Pure defaults

```bash
bash run_hires_fusion.sh video.mp4
```

Suffix: `_cmms`. Output filename: `video_final_sbs_halfwidth_cmms.mp4`.

The `_cmms` bit is there because `--color_match True --color_match_method meanstd` is the default; both are presence flags rather than numeric values. To get a truly empty suffix (matching the pre-default-change behavior), pass `--color_match False`:

```bash
bash run_hires_fusion.sh video.mp4 --color_match False
```

Suffix: _(empty)_. Output: `video_final_sbs_halfwidth.mp4`.

### Single override

```bash
bash run_hires_fusion.sh video.mp4 --max_disp 30
```

Suffix: `_md30_cmms`. Output: `video_final_sbs_halfwidth_md30_cmms.mp4`.

### Multiple overrides

```bash
bash run_hires_fusion.sh video.mp4 --max_disp 30 --zero_depth -0.1 --blur_sigma 10
```

Suffix: `_md30_zd-10_bs10_cmms`. Output: `video_final_sbs_halfwidth_md30_zd-10_bs10_cmms.mp4`.

### Reproducing legacy

```bash
bash run_hires_fusion.sh video.mp4 --zero_depth 0.5 --scale_factor 2.0
```

Suffix: `_zd50_sf2`. Output: `video_final_sbs_halfwidth_zd50_sf2.mp4`.

### Non-DepthCrafter source

```bash
bash run_hires_fusion.sh video.mp4 --depth_model dav2 --dav2_size large --max_disp 25
```

Suffix: `_dmdav2l_md25`. Note that `dm{...}` always comes first in the suffix, so depth-source identity is visually prominent.

---

## Reading a filename

Given a filename, you can recover the parameter set by parsing the suffix left to right. Each bit starts with its two-letter (or three-letter) code, followed by an integer or float.

### Example

```
camel_final_sbs_halfwidth_dmdav2l_md30_zd-20_sf1.5_pd9_bs10.mp4
```

Decoded:
- `dmdav2l` → `--depth_model dav2 --dav2_size large`
- `md30` → `--max_disp 30`
- `zd-20` → `--zero_depth -0.2` (divide by 100)
- `sf1.5` → `--scale_factor 1.5`
- `pd9` → `--mask_dilate_size 9`
- `bs10` → `--blur_sigma 10`

All other parameters are at their defaults.

### The `zero_depth` × 100 rule, both ways

| CLI input (`--zero_depth`) | stored parameter value | suffix bit |
|---:|---:|---|
| `0.0` (default) | 0.0 | _(omitted)_ |
| `0.25` | 0.25 | `zd25` |
| `0.3` | 0.30 | `zd30` |
| `0.5` | 0.50 | `zd50` |
| `1.0` | 1.00 | `zd100` |
| `-0.2` | −0.20 | `zd-20` |
| `50` | 50.0 | `zd5000` (out of meaningful range, see [STEREO_DEPTH_CONTROL.md](STEREO_DEPTH_CONTROL.md)) |

The suffix integer is always `round(zero_depth × 100)`. To recover the CLI value from the suffix, divide by 100.

---

## Full mode (`--full_param_names True`)

When the `--full_param_names True` flag is set, every parameter is included in the suffix regardless of whether it is at its default value. This is intended for archival runs where the parameter set should be visible in the filename without needing a separate log.

### Example

```bash
bash run_hires_fusion.sh video.mp4 --full_param_names True
```

Output (with all parameters at default):

```
video_final_sbs_halfwidth_md20_dr1920_upbic_tn2_zd0_sf1_dd0_pd5_bk21_bs7_sd0.mp4
```

Decoded: `max_disp=20, depth_res=1920, upscale=bicubic, tile_num=2, zero_depth=0, scale_factor=1, depth_dilate=0, mask_dilate=5, blur_ksize=21, blur_sigma=7, soft_mask_dilate=0`.

### When to use full mode

- Archiving a known-good parameter set for later reproduction.
- Producing comparison sweeps where you want every filename to show the full configuration.
- Running automated A/B suites where downstream tools parse the filename.

Not recommended for everyday use because the filenames get long.

---

## How it is implemented

The encoding lives in `hires_utils.py`:

- **`build_param_suffix(...)`** is the canonical encoder. All optional parameters are **keyword-only** with defaults that produce empty bits. Adding a new parameter requires keeping this property so existing files retain their identity.
- **`build_param_suffix_v2(depth_model, dav2_size, depth_path, **kwargs)`** wraps the canonical encoder and prepends the `_dm{name}` bit for depth-source identity. With `depth_model='depthcrafter'` (default), the dm-bit is empty and the v2 output is byte-equal to the v1 output.

The signature of `build_param_suffix()` is also used by other repositories that copy this file (notably `stereocrafter-3d-photo-4K`). Do not change the signature in a way that breaks compatibility — only additive keyword-only parameters with non-empty defaults that produce no bit.

### Filename order

The order of bits in the suffix is fixed in `build_param_suffix()`:

```
dm → md → zd → sf → dr → up → tn → dd → pd → bk → bs → sd
```

Stage 1-2 parameters come first, Stage 3 parameters next, Stage 4-6 parameters last. This roughly matches the pipeline flow and makes it easier to scan a filename for the stage you care about.

---

## Related documents

- [`STEREO_DEPTH_CONTROL.md`](STEREO_DEPTH_CONTROL.md) — meaning of the disparity-mapping parameters (`zero_depth`, `scale_factor`, `max_disp`).
- [`PARAMETER_TUNING.md`](PARAMETER_TUNING.md) — which stages need to rerun when a given parameter changes; sweep workflow.
- [`../README.md`](../README.md) — pipeline overview.
