# VS Code Remote-SSH Setup for H100 Server

One-time configuration to make VS Code feel native on the remote server. After this is done, opening, editing, debugging, and running files on the H100 works just like opening files locally.

## Prerequisites

On the **local machine** (your laptop):
- VS Code installed.
- Network access to the H100 server (SSH reachable, with key-based auth ideally; password auth works but you'll type it a lot).

On the **H100 server**:
- A user account.
- The conda environment used by stereocrafter-4K already created (e.g. `stock32` or `dav3`).
- The repo cloned somewhere (e.g. `~/stereocrafter-4K/`).

## Step 1: Install the Remote-SSH extension (local)

In VS Code on your laptop:

1. Open the Extensions panel (`Ctrl+Shift+X`).
2. Search for "Remote - SSH" by Microsoft.
3. Click Install.

This adds a green status indicator in the bottom-left corner that opens the remote connection menu.

## Step 2: Configure the SSH connection

Easiest path: edit your local `~/.ssh/config` (or `C:\Users\<you>\.ssh\config` on Windows) and add an entry. Example:

```
Host h100-lab
    HostName 192.168.1.42
    User seungho
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 60
    ServerAliveCountMax 120
```

`ServerAliveInterval` keeps the connection from dropping during long debug sessions where you've paused at a breakpoint.

Test it: from a regular terminal on the laptop, `ssh h100-lab` should drop you into a shell on the H100 with no prompts.

## Step 3: Connect from VS Code

1. Click the green corner indicator → `Remote-SSH: Connect to Host...` → pick `h100-lab` (or whatever you named the host).
2. A new VS Code window opens. The bottom-left corner now shows `SSH: h100-lab`.
3. `File → Open Folder...` → navigate to `~/stereocrafter-4K`. From here on, everything you do happens on the server.

## Step 4: Install required extensions on the remote

Some extensions need to be installed on the remote side (the "Install in SSH" button). The two that matter for this pipeline:

- **Python** (Microsoft) — provides the Python language server and debugger.
- **Pylance** (Microsoft) — type checking and IntelliSense; installs automatically with Python.

In the extensions panel while connected to the remote, search for each and click "Install in SSH: h100-lab".

## Step 5: Select the Python interpreter

stereocrafter-4K uses a specific conda environment. VS Code needs to know which one.

1. Open any `.py` file in the repo.
2. `Ctrl+Shift+P` → `Python: Select Interpreter`.
3. Pick the env, e.g. `~/anaconda3/envs/stock32/bin/python` or `~/anaconda3/envs/dav3/bin/python`.

The bottom-right of the editor now shows the selected interpreter. The debugger and integrated terminal will both use this env.

## Step 6: Workspace settings (recommended)

Create `.vscode/settings.json` in the repo:

```json
{
    "python.terminal.activateEnvironment": true,
    "python.analysis.typeCheckingMode": "basic",
    "files.exclude": {
        "**/__pycache__": true,
        "**/.pytest_cache": true,
        "outputs_hires_fusion/**/*.mp4": false
    },
    "search.exclude": {
        "outputs_hires_fusion": true,
        "measurements": true,
        "**/__pycache__": true
    }
}
```

`search.exclude` keeps the big output folders out of `Ctrl+Shift+F` (full-text search). Without this, searching the repo can be slow because of the many mp4 byte streams.

## Step 7: Integrated terminal

`Ctrl+`` ` (backtick) opens a terminal that's already on the remote, already in the right folder, and already in the right conda env. This is where you'll run `bash run_hires_fusion.sh ...` and `python tools/measure_color_match.py ...`.

If the env isn't auto-activated, run `conda activate stock32` once and it'll stick for the session.

## Common Remote-SSH issues

### Connection drops during long-running command
Long stage 1-2 / 3 runs can take 30+ minutes. If VS Code disconnects mid-run, the Python process may keep running on the server (good) but you lose the debugger session (bad).

Fix: bump `ServerAliveInterval` in `~/.ssh/config` to 60 or higher. If your network is unstable, use `tmux` on the server side for the actual run and reconnect at will:

```bash
tmux new -s pipeline
bash run_hires_fusion.sh video.mp4 ...   # runs inside tmux
# Ctrl+B, then D to detach. The pipeline keeps running.
# Later: tmux attach -t pipeline to reconnect.
```

### "Bad owner or permissions on ~/.ssh/config"
Either too-open or too-closed. On the laptop:
```bash
chmod 600 ~/.ssh/config
chmod 700 ~/.ssh
```

### High latency / typing lag
The Remote-SSH protocol bounces every keystroke to the server. Latency above ~100ms is noticeable. Two mitigations:

1. SSH multiplexing: add `ControlMaster auto`, `ControlPath ~/.ssh/cm_%r@%h:%p`, `ControlPersist 10m` to your `~/.ssh/config` host entry. Reuses one TCP connection for everything.
2. If you're on slow internet, "Code-Server" (open-source VS Code served by the H100 itself, accessed by browser) sometimes feels snappier because the editor lives on the server too. Different tradeoffs.

### `ImportError` for packages that exist when you `conda activate` manually
The interpreter VS Code picked isn't the one with the packages. Re-do Step 5 and confirm the path matches `which python` from an activated conda shell.

## What this lets you do

After Step 7, the following all work from VS Code on your laptop as if you were on the H100 directly:

- Edit any file in the repo.
- Open a terminal that's already on the server.
- Run `bash run_hires_fusion.sh ...` and see output in the integrated terminal.
- Set breakpoints in `stage456_fusion_sbs.py`, press F5, and debug as if local.
- Inspect mp4 files via VS Code's preview (right-click → Open Preview).
- View images (e.g. measurement plots) inline.

Next: see [`launch_configs.md`](launch_configs.md) for the actual debugger configurations.
