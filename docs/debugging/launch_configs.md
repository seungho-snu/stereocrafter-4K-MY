# Debugger Launch Configurations

Four ways to attach the VS Code debugger to stereocrafter-4K code, with the situations each is good for and copy-paste templates.

## Contents

- [Quick reference: when to use which method](#quick-reference-when-to-use-which-method)
- [Method A: launch.json direct run](#method-a-launchjson-direct-run)
- [Method B: attach to a running process](#method-b-attach-to-a-running-process)
- [Method C: postmortem (debug on crash)](#method-c-postmortem-debug-on-crash)
- [Method D: notebook cells (interactive analysis)](#method-d-notebook-cells-interactive-analysis)
- [Useful keyboard shortcuts](#useful-keyboard-shortcuts)

## Quick reference: when to use which method

| Situation | Best method |
|---|---|
| Debug a Python script you can run directly | A |
| Pipeline is started via `bash run_hires_fusion.sh` and you want to break mid-run | B |
| The script crashed and you want to inspect state at the crash point | C |
| Analyzing data (mp4 frames, summary.json, etc.) interactively | D |

You can combine them; for example, set up a launch config (A) plus a notebook (D) for the same task and switch between them.

## Method A: launch.json direct run

The standard VS Code debugging flow. Create `.vscode/launch.json` and define one entry per scenario.

### Setup

In the repo root on the remote server, create `.vscode/launch.json`. **One file holds all configurations**, and you switch between them using the dropdown in VS Code's Run and Debug panel. The configurations below cover every stage and the measurement tool; pick what you need at run time.

Note on argument syntax: the stage scripts use `python-fire`, which accepts both `--name value` and `--name=value` styles. Both work in `launch.json`. Boolean values must be the strings `"True"` / `"False"` (capital T/F is fire's convention; lowercase also works).

Note on JSON format: VS Code's `launch.json` is actually JSONC — JSON with Comments — so `//` line comments and trailing commas are both supported there even though standard `json.loads` rejects them. The template below uses `//` for stage section headers; that's intentional and works as-is in VS Code. If you copy the template into a tool that requires strict JSON, strip the comment lines first.

#### Full template

Each config below uses the "opt-1" pattern: the `args` array contains only flags whose value differs from the default (or which the config explicitly intends to set, like input paths). The other available knobs for that script are listed as JSONC comments inside the same `args` block so you can see what's tunable without reading source code, and copy a comment line into the active args when you want to override a default.

The default values shown in comments are the actual `def main(...)` defaults from each `stage*.py` as of this writing; cross-checked against `hires_utils.build_param_suffix()`. If you see drift between a comment and the real default, the source code wins — please file an issue.

```json
{
    "version": "0.2.0",
    "configurations": [
        // ============================================================
        // Stage 1-2: depth + ForwardWarp splatting
        // ============================================================
        {
            "name": "Stage 1-2: DepthCrafter (default)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage12_depth_splat.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion"
                // Other knobs (omit to use defaults shown):
                //   --depth_res 1920              (long-side, 64-multiple)
                //   --max_disp 20                 (peak disparity in px at 4K)
                //   --zero_depth 0.0              (convergence plane; 0..1)
                //   --scale_factor 1.0            (post-scale disparity multiplier)
                //   --upscale_method bicubic      (bicubic|lanczos|bilinear|area)
                //   --tile_num 2                  (depth inference tiling)
                //   --depth_dilate_size 0         (silhouette dilation kernel; try 5/7/11)
                //   --debug_dilation False        (write pre-dilation outputs too)
                //   --process_length -1           (-1 = full video; or e.g. 50 for quick test)
                //   --splat_batch_size 4          (ForwardWarp batch on GPU)
                //   --full_param_names False      (emit every param in suffix)
                //   --skip_existing True          (reuse cached outputs)
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 1-2 v2: Depth Anything V2",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage12_depth_v2.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--dav2_input_size", "1078",
                "--temporal_sigma", "1.5"
                // Other knobs (omit to use defaults shown):
                //   --dav2_backend native         (native|hf)
                //   --dav2_checkpoint <path>      (None = auto: weights/depth_anything_v2_<enc>.pth)
                //   --max_disp 20
                //   --zero_depth 0.0
                //   --scale_factor 1.0
                //   --upscale_method bicubic
                //   --tile_num 2
                //   --depth_dilate_size 0
                //   --debug_dilation False
                //   --process_length -1
                //   --splat_batch_size 4
                //   --full_param_names False
                //   --skip_existing True
                // DepthCrafter-only (ignored under --depth_model dav2):
                //   --depth_res                   (use --dav2_input_size instead)
                //   --pre_trained_path
                //   --depthcrafter_path
                // External-only:
                //   --depth_model external --depth_path ... --invert_depth False
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },

        // ============================================================
        // Stage 3: SVD inpainting (the GPU-heaviest step)
        // ----------------------------------------------------------
        // CRITICAL: stage 3 reads stage 1-2's *_warped/*_mask outputs
        // via filename suffix matching. The depth_model arg must
        // EXACTLY match the upstream stage 1-2 invocation, otherwise
        // stage 3 looks for the wrong filename and fails with
        // 'mask/warped not found'.
        //   stage 1-2 with --depth_model depthcrafter (default)
        //     => stage 3 must use --depth_model depthcrafter (default)
        //   stage 1-2 with --depth_model dav2 --dav2_size large
        //     => stage 3 must use --depth_model dav2 --dav2_size large
        // The two configs below correspond to those two cases.
        // ============================================================
        {
            "name": "Stage 3: SVD inpainting (DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage3_grid_inpaint.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion"
                // Other knobs (omit to use defaults shown):
                //   --depth_res 1920              (must match the upstream stage 1-2 run)
                //   --max_disp 20                 (must match upstream)
                //   --zero_depth 0.0              (must match upstream)
                //   --scale_factor 1.0            (must match upstream)
                //   --upscale_method bicubic      (must match upstream)
                //   --tile_num 2                  (lower if OOM; affects upstream cache match)
                //   --depth_dilate_size 0         (must match upstream)
                //   --depth_model depthcrafter    (DEFAULT here; matches stage 1-2 default)
                //   --pre_trained_path ./weights/stable-video-diffusion-img2vid-xt-1-1
                //   --stereocrafter_path ./weights/StereoCrafter
                //   --full_param_names False
                //   --skip_existing True
            ],
            "env": {
                "CUDA_VISIBLE_DEVICES": "0",
                "PYTHONUNBUFFERED": "1",
                "CUDA_LAUNCH_BLOCKING": "1"
            },
            "justMyCode": false
        },
        {
            "name": "Stage 3: SVD inpainting (DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage3_grid_inpaint.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large"
                // depth_model + dav2_size above produce the _dmdav2l
                // suffix that matches stage12_depth_v2.py's output.
                // Other knobs (omit to use defaults shown):
                //   --max_disp 20                 (must match upstream)
                //   --zero_depth 0.0              (must match upstream)
                //   --scale_factor 1.0            (must match upstream)
                //   --upscale_method bicubic      (must match upstream)
                //   --tile_num 2                  (lower if OOM)
                //   --depth_dilate_size 0         (must match upstream)
                //   --stereocrafter_path ./weights/StereoCrafter
                //   --full_param_names False
                //   --skip_existing True
                // Note: --depth_res is NOT relevant under DAv2 upstream
                // (the warped/mask resolution was set by --dav2_input_size
                // at stage 1-2 time and is baked into the cached files).
            ],
            "env": {
                "CUDA_VISIBLE_DEVICES": "0",
                "PYTHONUNBUFFERED": "1",
                "CUDA_LAUNCH_BLOCKING": "1"
            },
            "justMyCode": false
        },

        // ============================================================
        // Stage 4-6: fusion + SBS halfwidth.
        // ----------------------------------------------------------
        // Same upstream-matching requirement as stage 3: stage 4-6
        // reads stage 1-2's warped/mask AND stage 3's inpaint_sbs
        // via filename suffix matching. depth_model/dav2_size must
        // match the upstream stages exactly. Two 'defaults' configs
        // below cover the two upstream paths; the cm-sweep variants
        // assume DepthCrafter upstream and can be cloned with the
        // --depth_model dav2 --dav2_size large arg added when needed.
        //
        // Multiple presets for the most common color_match sweeps.
        // The first config shows ALL knobs in comments; subsequent
        // configs omit the comment block to keep the file readable
        // (they share the same knob set).
        // ============================================================
        {
            "name": "Stage 4-6: defaults (cmms, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion"
                // Other knobs (omit to use defaults shown).
                // Upstream-matching (must match stage 1-2 and stage 3 run):
                //   --depth_res 1920
                //   --max_disp 20
                //   --zero_depth 0.0
                //   --scale_factor 1.0
                //   --upscale_method bicubic
                //   --tile_num 2
                //   --depth_dilate_size 0
                //   --depth_model depthcrafter    (or dav2 / external)
                //   --dav2_size large
                //   --depth_path <path>
                // Stage 4-6 specific -- mask geometry:
                //   --mask_dilate_size 5          (pre-blur dilate kernel; try 9/15/21)
                //   --blur_ksize 21               (Gaussian kernel size; must be odd)
                //   --blur_sigma 7.0              (Gaussian sigma)
                //   --soft_mask_dilate_size 0     (post-blur soft-mask dilate; try 5/11)
                // Stage 4-6 specific -- color correction:
                //   --color_match True            (False to disable)
                //   --color_match_method meanstd  (mean|meanstd|boundary|lab_meanstd|lab_boundary)
                //   --debug_color_match False     (writes _cm_pre/_cm_post intermediates)
                //   --boundary_dither False       (transition-band dithering)
                //   --dither_amount 2             (1..5; only when boundary_dither True)
                //   --dither_pattern uniform      (uniform|bayer; bayer for slow/static content)
                //   --dither_region transition    (transition|hole|global; where noise is applied)
                //   --dither_edge_aware False     (suppress dither at strong edges)
                //   --dither_edge_threshold 0.1   (Sobel gradient threshold for edge-aware)
                // Stage 4-6 specific -- debug dumping (single-frame PNG inspection):
                //   --dump_dither_debug False     (when True, dumps 11 intermediate PNGs)
                //   --dither_debug_frame 0        (which frame's pipeline to dump)
                // Stage 4-6 specific -- debug:
                //   --debug_fusion False          (writes pre/post intermediates)
                // Generic:
                //   --full_param_names False
                //   --skip_existing True
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: defaults (cmms, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large"
                // depth_model + dav2_size above are NOT defaults for this
                // stage; they're required to match the upstream
                // stage 1-2 v2 run and route the suffix lookup to
                // _stage2_4k_warped_dmdav2l.mp4 etc.
                // Same other knobs as the DepthCrafter upstream config;
                // see "Stage 4-6: defaults (cmms, DepthCrafter upstream)"
                // for the full list. To run a Lab method or dither variant
                // with DAv2 upstream, clone one of the cm-sweep configs
                // and add these two --depth_model/--dav2_size lines.
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/mean (DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "mean",
                "--debug_color_match", "True"
                // See "Stage 4-6: defaults (cmms, DepthCrafter upstream)" config for the full knob list.
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/boundary (DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "boundary",
                "--debug_color_match", "True"
                // See "Stage 4-6: defaults (cmms, DepthCrafter upstream)" config for the full knob list.
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary (DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--debug_color_match", "True"
                // See "Stage 4-6: defaults (cmms, DepthCrafter upstream)" config for the full knob list.
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd (DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_meanstd",
                "--debug_color_match", "True"
                // Lab-space Reinhard mean+std transfer. Same algorithm as
                // 'meanstd' (the default cmms) but operates on L*/a*/b*
                // channels rather than R/G/B. Explicitly matches ΔL* on
                // top of chroma. Worth comparing against cmms and cmlb
                // to see whether the lightness-axis benefit lives in the
                // global transfer (this config) or in the per-hole local
                // adjustment (cmlb).
                // Output suffix: _cmlms.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/mean (DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "mean",
                "--debug_color_match", "True"
                // Output suffix: _dmdav2l_cm.mp4 (the dmdav2l prefix matches
                // the upstream stage 1-2 v2 output; cm is the RGB-mean method).
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/boundary (DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "boundary",
                "--debug_color_match", "True"
                // Output suffix: _dmdav2l_cmb.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary (DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_boundary",
                "--debug_color_match", "True"
                // Output suffix: _dmdav2l_cmlb.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd (DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_meanstd",
                "--debug_color_match", "True"
                // Lab-space global mean+std transfer with DAv2 upstream.
                // Output suffix: _dmdav2l_cmlms.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (uniform/transition, baseline, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2"
                // Defaults: --dither_pattern uniform --dither_region transition
                //           --dither_edge_aware False
                // Output suffix: _cmlb_dth2.mp4
                // See "Stage 4-6: defaults (cmms, DepthCrafter upstream)" config for the full knob list.
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (bayer, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer"
                // Bayer 4x4 ordered pattern + per-frame phase shift.
                // More effective than uniform on slow/static content where
                // per-pixel iid noise can read as flicker. Output suffix:
                // _cmlb_dthb2.mp4 (note the 'b' after 'dth' for bayer).
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (uniform, hole region, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_region", "hole"
                // Extends post-fusion RGB noise into the inpaint plateau
                // (not just the transition ramp). Targets chroma banding
                // INSIDE flat hole interiors, in addition to the boundary.
                // Splat region (original content) still untouched.
                // Output suffix: _cmlb_dth2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (bayer + hole, recommended, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole"
                // Combines structured Bayer pattern with hole-region coverage.
                // Best starting point for content where both the boundary
                // contour AND plateau banding are visible. Output suffix:
                // _cmlb_dthb2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (bayer + hole + edge-aware, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole",
                "--dither_edge_aware", "True"
                // Strongest dither configuration. Adds Sobel-based edge
                // preservation -- dithering is suppressed at strong edges
                // (eyes, teeth, fine textures) so the noise doesn't read
                // as speckle on sharp inpaint detail. Worth comparing
                // against the no-edge-aware variant by eye to confirm
                // the suppression doesn't leave a visible band of
                // not-yet-dithered banding around edges. ~30ms extra per
                // 4K frame for the Sobel computation. Output suffix:
                // _cmlb_dthb2he.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (uniform/transition, baseline, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2"
                // Defaults: uniform pattern, transition region, no edge-aware.
                // Output suffix: _cmlms_dth2.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (bayer, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer"
                // Output suffix: _cmlms_dthb2.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (uniform, hole region, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_region", "hole"
                // Output suffix: _cmlms_dth2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (bayer + hole, recommended, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole"
                // Output suffix: _cmlms_dthb2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (bayer + hole + edge-aware, DepthCrafter upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole",
                "--dither_edge_aware", "True"
                // Output suffix: _cmlms_dthb2he.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },

        {
            "name": "Stage 4-6: cm/lab_boundary + dither (uniform/transition, baseline, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2"
                // Defaults: uniform pattern, transition region, no edge-aware.
                // Output suffix: _dmdav2l_cmlb_dth2.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (bayer, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer"
                // Output suffix: _dmdav2l_cmlb_dthb2.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (uniform, hole region, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_region", "hole"
                // Output suffix: _dmdav2l_cmlb_dth2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (bayer + hole, recommended, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole"
                // Output suffix: _dmdav2l_cmlb_dthb2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_boundary + dither (bayer + hole + edge-aware, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole",
                "--dither_edge_aware", "True"
                // Output suffix: _dmdav2l_cmlb_dthb2he.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (uniform/transition, baseline, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2"
                // Output suffix: _dmdav2l_cmlms_dth2.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (bayer, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer"
                // Output suffix: _dmdav2l_cmlms_dthb2.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (uniform, hole region, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_region", "hole"
                // Output suffix: _dmdav2l_cmlms_dth2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (bayer + hole, recommended, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole"
                // Output suffix: _dmdav2l_cmlms_dthb2h.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: cm/lab_meanstd + dither (bayer + hole + edge-aware, DAv2 upstream)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--depth_model", "dav2",
                "--dav2_size", "large",
                "--color_match_method", "lab_meanstd",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole",
                "--dither_edge_aware", "True"
                // Output suffix: _dmdav2l_cmlms_dthb2he.mp4
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },
        {
            "name": "Stage 4-6: dither debug PNG dump (bayer + hole + edge-aware, frame 30)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/stage456_fusion_sbs.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--input_video", "videos/CAMEL01.mp4",
                "--save_dir", "outputs_hires_fusion",
                "--color_match_method", "lab_boundary",
                "--boundary_dither", "True",
                "--dither_amount", "2",
                "--dither_pattern", "bayer",
                "--dither_region", "hole",
                "--dither_edge_aware", "True",
                "--dump_dither_debug", "True",
                "--dither_debug_frame", "30"
                // Writes 9 intermediate PNGs for frame 30 alongside the
                // normal mp4 output. Files: <stem>_dither_debug_cmlb_dthb2he_f30_NN_*.png
                //   01_soft_raw         02_transition         03_zone_raw
                //   04_edge_magnitude   05_edge_weight        06_zone_final
                //   07_rgb_noise        08_fused_before_noise 09_fused_final
                // Dithering is applied ONLY to the fused RGB output, not to
                // the fusion soft mask (soft_raw is shown for reference).
                // For DAv2 upstream, also pass --depth_model dav2 --dav2_size large.
                // To inspect another frame, change --dither_debug_frame.
                // The dump is single-frame only -- the rest of the video
                // processes normally with no overhead.
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            "justMyCode": false
        },

        // ============================================================
        // Measurement tool
        // ============================================================
        {
            "name": "Measure: fused/hole (default eval)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/tools/measure_color_match.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--stem", "CAMEL01",
                "--outputs-dir", "outputs_hires_fusion",
                "--save-dir", "measurements/CAMEL01_fused",
                "--mode", "fused",
                "--eval-region", "hole",
                "--n-frames", "5"
                // Other knobs (omit to use defaults shown):
                //   --max-frames 200              (upper bound on memory)
                //   --frame-indices "0,30,60"     (override auto-pick)
                //   --row-range "1080:1100"       (restrict eval to row band)
                //   --col-range "2890:2965"       (restrict eval to col band)
            ],
            "justMyCode": false
        },
        {
            "name": "Measure: raw/non_hole (SVD bias direct)",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/tools/measure_color_match.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--stem", "CAMEL01",
                "--outputs-dir", "outputs_hires_fusion",
                "--save-dir", "measurements/CAMEL01_raw",
                "--mode", "raw",
                "--eval-region", "non_hole",
                "--n-frames", "5"
                // Requires the upstream pipeline to have been run with
                // --debug_color_match True to generate the _cm_pre*.mp4
                // and _cm_post*.mp4 intermediates.
                // See "Measure: fused/hole" config for the full knob list.
            ],
            "justMyCode": false
        },
        {
            "name": "Measure: targeted frame/row/col",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/tools/measure_color_match.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "args": [
                "--stem", "CAMEL01",
                "--outputs-dir", "outputs_hires_fusion",
                "--save-dir", "measurements/CAMEL01_targeted",
                "--mode", "fused",
                "--eval-region", "hole",
                "--frame-indices", "42",
                "--row-range", "1080:1100",
                "--col-range", "2890:2965"
                // Useful when reproducing a specific visible artifact
                // by frame and coordinates.
            ],
            "justMyCode": false
        }
    ],

    // Compound configurations: run multiple configs in sequence with one
    // click. Useful for fresh runs from a clean output directory. For
    // partial reruns, launch the individual stage config instead so
    // skip_existing logic only fires on truly cached outputs.
    "compounds": [
        {
            "name": "Full pipeline (DepthCrafter): stages 1-2 + 3 + 4-6",
            "configurations": [
                "Stage 1-2: DepthCrafter (default)",
                "Stage 3: SVD inpainting (DepthCrafter upstream)",
                "Stage 4-6: defaults (cmms, DepthCrafter upstream)"
            ],
            "stopAll": true
        },
        {
            "name": "Full pipeline (DAv2): stages 1-2 v2 + 3 + 4-6",
            "configurations": [
                "Stage 1-2 v2: Depth Anything V2",
                "Stage 3: SVD inpainting (DAv2 upstream)",
                "Stage 4-6: defaults (cmms, DAv2 upstream)"
            ],
            "stopAll": true
        }
    ]
}
```

Key options used above:

- `"console": "integratedTerminal"` — output goes to VS Code's terminal panel where you can also type. Without this, stdout shows in a debug-specific panel that doesn't accept input.
- `"justMyCode": false` — lets you step into third-party libraries (numpy, torch, opencv, decord). Useful for diagnosing what these libraries actually do with your inputs. Off by default in VS Code so the default-on setting hides bugs that come from library calls.
- `"env"` — set env vars without polluting the shell. `CUDA_VISIBLE_DEVICES` picks which GPU; `PYTHONUNBUFFERED=1` makes prints appear immediately (otherwise prints can be buffered until the program ends); `CUDA_LAUNCH_BLOCKING=1` on the stage 3 config forces synchronous CUDA so error tracebacks point at the real line (see [`gpu_cuda_tips.md`](gpu_cuda_tips.md)).

### Why per-stage configurations matter

Each stage has different needs:

- **Stage 1-2** uses depth model (DepthCrafter or DAv2) + custom CUDA ForwardWarp kernel. Outputs `_stage2_4k_warped.mp4` and `_stage2_4k_mask.mp4`. Runtime: minutes.
- **Stage 3** loads the SVD-XT model (~10 GB VRAM) and runs the diffusion inpainting. The heaviest step. Outputs `_stage3_*_inpainting_results_sbs.mp4`. Runtime: 10-30 min depending on `--tile_num` and clip length. Worth enabling `CUDA_LAUNCH_BLOCKING=1` here when debugging.
- **Stage 4-6** is CPU-bound (numpy + skimage + cv2). Cheap to iterate. Most color-match work happens here, so several preset configs make sense.

Picking the right entry from the dropdown also tells VS Code which `program` to launch — different stages call different Python files. There is no auto-detection from breakpoint location, so the config has to match the file you want to start.

### Upstream-matching (avoid the "warped/mask not found" trap)

Stages 3 and 4-6 don't re-run depth or splatting; they read the upstream stage 1-2 outputs from disk. The match is done by filename suffix:

- Stage 1-2 with `--depth_model depthcrafter` (default) produces `<stem>_stage2_4k_warped.mp4` (no suffix).
- Stage 1-2 v2 with `--depth_model dav2 --dav2_size large` produces `<stem>_stage2_4k_warped_dmdav2l.mp4`.
- Stage 3 / 4-6 look for whichever filename their own `--depth_model` / `--dav2_size` args resolve to. If those don't match the upstream invocation, they fail with `FileNotFoundError` referring to a filename that was never written.

The launch.json template above provides paired configs for both paths:

- "Stage 1-2: DepthCrafter (default)" → "Stage 3: SVD inpainting (DepthCrafter upstream)" → "Stage 4-6: defaults (cmms, DepthCrafter upstream)"
- "Stage 1-2 v2: Depth Anything V2" → "Stage 3: SVD inpainting (DAv2 upstream)" → "Stage 4-6: defaults (cmms, DAv2 upstream)"

The two compound configurations at the bottom of the template (`Full pipeline (DepthCrafter)` and `Full pipeline (DAv2)`) chain the right three configs in sequence so you can rerun a full pipeline with one click.

If you create a custom config and stages 3 / 4-6 report "Stage 1-2 outputs missing", the first thing to check is whether `--depth_model` (and `--dav2_size`, if applicable) match the upstream config exactly.

### Usage

1. Open a `.py` file in the repo.
2. Click in the gutter (left of line numbers) on the line where you want to stop → red dot appears (breakpoint).
3. Switch to the Run and Debug panel (left sidebar, the play-with-bug icon, or `Ctrl+Shift+D`).
4. Pick your configuration from the dropdown.
5. Click the green play button (or press `F5`).
6. Execution pauses at the breakpoint. Right panel shows local variables, call stack, and watch expressions.

### Conditional breakpoints

Right-click a breakpoint → Edit Breakpoint... → enter a Python expression. The debugger only stops when the expression is true.

Useful for stereocrafter-4K patterns:

```python
# Only stop on a specific frame in a loop over t:
t == 42

# Only stop when an array has unexpected stats:
inpaint_right_4k.mean() > 200

# Only stop on the first iteration where a hole has zero ring pixels:
ring.sum() < min_ring_pixels
```

Avoids stopping on every frame of a 100-frame loop.

## Method B: attach to a running process

When the pipeline starts via `bash run_hires_fusion.sh ...` or a similar shell wrapper, launching from VS Code doesn't reproduce the exact env the shell sets up. Better to start it the normal way and attach the debugger.

### Setup: add debugpy entry to the code

In the Python file where you want to break (e.g. `stage456_fusion_sbs.py`), add at the top of `main` or before the function you care about:

```python
import debugpy
debugpy.listen(("0.0.0.0", 5678))
print("[debugpy] waiting for VS Code attach on port 5678...", flush=True)
debugpy.wait_for_client()
print("[debugpy] client attached, continuing", flush=True)
```

The `wait_for_client()` call blocks until VS Code connects. Remove these lines after you're done debugging (or keep them gated behind a `--debug` flag).

### Setup: add attach config to launch.json

```json
{
    "name": "Attach to running pipeline",
    "type": "debugpy",
    "request": "attach",
    "connect": {
        "host": "localhost",
        "port": 5678
    },
    "pathMappings": [
        {
            "localRoot": "${workspaceFolder}",
            "remoteRoot": "${workspaceFolder}"
        }
    ],
    "justMyCode": false
}
```

The `pathMappings` block keeps source-file paths consistent so breakpoints in your edited files actually fire.

### Usage

1. In the integrated terminal: `bash run_hires_fusion.sh video.mp4 ...`
2. When the terminal prints `[debugpy] waiting for VS Code attach`, the pipeline is paused.
3. In VS Code: `F5` → pick "Attach to running pipeline".
4. The pipeline continues; the debugger now controls it. Breakpoints set in any of the loaded `.py` files will fire.
5. After the debug session ends, the pipeline runs to completion normally.

### Variant: attach without source modification (via env var)

If you want to be able to enable/disable debugging without editing the code, gate the debugpy block on an env var:

```python
import os
if os.environ.get("STEREO_DEBUG"):
    import debugpy
    debugpy.listen(("0.0.0.0", 5678))
    print(f"[debugpy] waiting for attach on port 5678...", flush=True)
    debugpy.wait_for_client()
```

Then run with `STEREO_DEBUG=1 bash run_hires_fusion.sh ...` to enable, or skip the env var for normal runs.

## Method C: postmortem (debug on crash)

When the pipeline crashes and you want to inspect state at the failure point.

### Option 1: VS Code "Raised Exceptions" toggle

1. Start a launch config (Method A) normally.
2. In the Run and Debug panel, find the "Breakpoints" subsection.
3. Check the box next to "Raised Exceptions".
4. When any exception is raised — even one that gets caught later — the debugger stops at the raise point with full state visible.

Caveat: this catches every raise, including ones in numpy and other libraries that get handled internally. Useful for unexpected crashes; noisy if the code does its own try/except in normal flow. The "Uncaught Exceptions" toggle is narrower — only the uncaught ones — and is the better default.

### Option 2: classic pdb postmortem

If you started the pipeline outside VS Code (e.g. via SSH terminal, no debugger attached) and it crashed:

```bash
python -m pdb -c continue stage456_fusion_sbs.py --input video.mp4 ...
```

`-c continue` makes pdb start the script normally (instead of pausing at line 1). When the script crashes, pdb drops into a postmortem prompt at the failure point.

Pdb commands cheat sheet:
- `bt` — backtrace (where am I in the call stack)
- `l` — list source around the current line
- `p variable_name` — print value
- `pp variable_name` — pretty-print (for dicts, arrays)
- `u` / `d` — move up / down the call stack
- `q` — quit

Useful for CI failures where you don't have a VS Code session open.

### Option 3: install global postmortem hook

For development sessions where you want any uncaught exception to drop into pdb automatically, put this at the top of the script:

```python
import sys
def _postmortem(type, value, tb):
    import traceback, pdb
    traceback.print_exception(type, value, tb)
    pdb.post_mortem(tb)
sys.excepthook = _postmortem
```

Don't leave this in production code — it converts crashes into interactive prompts, which is bad if the script is supposed to fail loudly on a CI server.

## Method D: notebook cells (interactive analysis)

Best for analyzing measurement output, sampling specific frame regions, plotting, or building one-off scripts that you want to iterate on quickly.

### Setup

VS Code recognizes `.py` files with `# %%` comments as cell-divided notebooks. No `.ipynb` file needed.

Create e.g. `scratch/analyze_step_boundary.py`:

```python
# %% Setup
import numpy as np
from decord import VideoReader, cpu

STEM = "CAMEL01"
OUTPUTS = "outputs_hires_fusion"

# %% Load three videos for comparison
vr_splat = VideoReader(f"{OUTPUTS}/{STEM}_stage2_4k_warped.mp4", ctx=cpu(0))
vr_meanstd = VideoReader(f"{OUTPUTS}/{STEM}_stage5_4k_fused_right_cmms.mp4", ctx=cpu(0))
vr_labb = VideoReader(f"{OUTPUTS}/{STEM}_stage5_4k_fused_right_cmlb.mp4", ctx=cpu(0))

FRAME = 42
splat = vr_splat.get_batch([FRAME]).asnumpy()[0]
meanstd = vr_meanstd.get_batch([FRAME]).asnumpy()[0]
labb = vr_labb.get_batch([FRAME]).asnumpy()[0]
print(f"shapes: {splat.shape}")

# %% Compare a specific row across all three
ROW = 1080
for c in range(2890, 2970, 4):
    s = splat[ROW, c]
    m = meanstd[ROW, c]
    l = labb[ROW, c]
    print(f"col {c}: splat={s} cmms={m} cmlb={l}")

# %% Lab analysis of the same region
from skimage.color import rgb2lab
s_lab = rgb2lab(splat[None, ROW:ROW+1, 2890:2970] / 255.0)[0, 0]
m_lab = rgb2lab(meanstd[None, ROW:ROW+1, 2890:2970] / 255.0)[0, 0]
print(f"splat L* range:   {s_lab[:, 0].min():.2f} to {s_lab[:, 0].max():.2f}")
print(f"cmms L* range:    {m_lab[:, 0].min():.2f} to {m_lab[:, 0].max():.2f}")
print(f"max ΔL*:          {np.abs(m_lab[:, 0] - s_lab[:, 0]).max():.3f}")

# %% Visualize the boundary region
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].imshow(splat[1060:1110, 2870:2980]); axes[0].set_title("splat")
axes[1].imshow(meanstd[1060:1110, 2870:2980]); axes[1].set_title("cm/meanstd")
axes[2].imshow(labb[1060:1110, 2870:2980]); axes[2].set_title("cm/lab_boundary")
plt.tight_layout()
plt.show()
```

### Usage

Above each cell delimiter (`# %%`), a "Run Cell" link appears. Click it (or `Shift+Enter`). The cell runs in a persistent Python kernel; variables stay in memory across cells. Plots render inline in a side panel.

This is the right tool when:
- You don't know exactly what you're looking for yet (exploration).
- You want to keep a record of the analysis steps you tried.
- You need to flip quickly between data inspection and small code experiments.

### Tips for notebook-style analysis

- Put the heavy `VideoReader` setup in a cell you only run once. Subsequent cells can keep using the same `vr` object.
- Use `del large_array` to free memory between cells if you load big frames.
- `import importlib; importlib.reload(my_module)` reloads code you've edited without restarting the kernel. Useful when iterating on a function used inside the notebook.
- `%matplotlib inline` for static plots; `%matplotlib widget` for zoomable interactive plots (requires `ipympl`).

## Useful keyboard shortcuts

| Action | Shortcut |
|---|---|
| Start debugging | `F5` |
| Continue (after pause) | `F5` |
| Step Over (next line) | `F10` |
| Step Into (into function call) | `F11` |
| Step Out (back to caller) | `Shift+F11` |
| Stop debugging | `Shift+F5` |
| Restart debug session | `Ctrl+Shift+F5` |
| Toggle breakpoint on current line | `F9` |
| Open Run and Debug panel | `Ctrl+Shift+D` |
| Open Debug Console (eval expressions) | `Ctrl+Shift+Y` |
| Open integrated terminal | `` Ctrl+` `` |
| Run current cell (in `# %%` mode) | `Shift+Enter` or click "Run Cell" |

The Debug Console (`Ctrl+Shift+Y`) is especially useful: while paused at a breakpoint, you can type any Python expression and see its evaluation, with access to all current locals. Examples:

```
> inpaint_right_4k[42, 1080, 2950]
array([138,  28,  16], dtype=uint8)

> mask_binary[42].sum() / mask_binary[42].size
0.10937...

> np.where(mask_binary[42, 1080] > 0)[0][:10]
array([2890, 2891, 2892, ...])
```

The Watch panel (in the Run and Debug sidebar) lets you pin expressions that re-evaluate every step, which is useful when you want to track e.g. the per-iteration value of `lid` or `n_corrected_total` while stepping through a loop.

Next: see [`gpu_cuda_tips.md`](gpu_cuda_tips.md) for GPU-specific debugging patterns.
