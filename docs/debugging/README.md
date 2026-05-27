# Debugging stereocrafter-4K on a Remote H100 Server

This folder collects practical guidance for debugging the hi-res 4K fusion pipeline when it's running on a remote GPU server (typical setup: H100 server in a lab or cluster, accessed via VS Code Remote-SSH from a local laptop).

The pipeline mixes Python, bash wrappers, CUDA kernels, and several GB of video tensors, which makes some debugging patterns more useful than others. This guide covers the patterns that actually work for this codebase.

## Contents

- [`vscode_remote_setup.md`](vscode_remote_setup.md) — One-time environment setup: Remote-SSH extension, Python interpreter selection, recommended workspace settings. Read first if VS Code on the server doesn't already feel like local.
- [`launch_configs.md`](launch_configs.md) — Four debugging patterns (launch, attach, postmortem, notebook cells) with copy-pasteable `launch.json` templates. The bulk of the practical content lives here.
- [`gpu_cuda_tips.md`](gpu_cuda_tips.md) — CUDA-specific tricks: forcing synchronous execution to surface real error locations, memory profiling, tensor inspection in the debugger.
- [`pipeline_scenarios.md`](pipeline_scenarios.md) — Recipes keyed to actual debugging tasks that come up in stereocrafter-4K: stage 1-2 ForwardWarp, stage 4-6 fusion, color_match methods, the measurement tool, OOM diagnosis.

## Quickstart

If you just want to put a breakpoint in `_color_match_lab_boundary` and see what's happening, the shortest path is:

1. Open VS Code on your laptop.
2. `Ctrl+Shift+P` → `Remote-SSH: Connect to Host` → pick your H100 server.
3. Once connected, open the `stereocrafter-4K` folder.
4. `Ctrl+Shift+P` → `Python: Select Interpreter` → pick your conda env (e.g. `~/anaconda3/envs/stock32/bin/python`).
5. Create `.vscode/launch.json` (or open the existing one) and paste the full template from [`launch_configs.md`](launch_configs.md). It includes one entry for **each pipeline stage** (1-2, 1-2 v2, 3, 4-6) and **each common sweep variant** (cm/mean, cm/boundary, cm/lab_boundary, cm/lab_boundary + dither), plus the measurement tool — pick the right one from the dropdown.
6. Open the relevant Python file (e.g. `stage456_fusion_sbs.py`), click in the left margin next to the line you want to stop at — a red dot appears.
7. `F5` → pick the matching configuration → execution stops at your breakpoint with the full stack and locals on the right.

If that path doesn't work for your particular scenario (e.g. you start the pipeline through `run_hires_fusion.sh` and want to attach mid-run), see the "Attach to running process" pattern in [`launch_configs.md`](launch_configs.md).

## Conventions used in these documents

- Code blocks marked `bash` are for the H100 server's terminal (usually VS Code's integrated terminal after Remote-SSH attached).
- Code blocks marked `python` are Python snippets meant to go into source files or the VS Code Debug Console.
- Code blocks marked `json` are `launch.json` fragments.
- `${workspaceFolder}` is a VS Code variable that resolves to the open repo root on the remote server.
- `<stem>` placeholders are the input video's filename without extension (e.g. `CAMEL01` for `CAMEL01.mp4`).
