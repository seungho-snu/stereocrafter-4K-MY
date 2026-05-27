# GPU and CUDA Debugging Tips

stereocrafter-4K hits the GPU at several points: DepthCrafter or DAv2 in stage 1-2, StereoCrafter's SVD inpainting in stage 3, the ForwardWarp CUDA kernel for splatting, and several PyTorch ops in stages 4-6. The patterns below address the common ways GPU code misleads a regular Python debugger.

## Contents

- [Asynchronous error locations: CUDA_LAUNCH_BLOCKING](#asynchronous-error-locations-cuda_launch_blocking)
- [Memory monitoring](#memory-monitoring)
- [OOM diagnosis](#oom-diagnosis)
- [Tensor inspection in the debugger](#tensor-inspection-in-the-debugger)
- [Multi-GPU selection (the H100 + TITAN Xp case)](#multi-gpu-selection-the-h100--titan-xp-case)
- [NaN / Inf detection](#nan--inf-detection)
- [cuDNN / cuBLAS nondeterminism](#cudnn--cublas-nondeterminism)

## Asynchronous error locations: CUDA_LAUNCH_BLOCKING

By default PyTorch launches CUDA kernels asynchronously. Errors raised by a kernel surface only at the next CPU-GPU sync (often several lines or several function calls later than the actual problem). This means tracebacks point at the wrong line.

The fix is to force synchronous execution for the debug run:

```json
"env": {
    "CUDA_VISIBLE_DEVICES": "0",
    "CUDA_LAUNCH_BLOCKING": "1",
    "PYTHONUNBUFFERED": "1"
}
```

Now every CUDA call blocks until done, and the traceback points at the actual offending line. The cost is slower execution (each kernel call has its sync overhead exposed); turn it off for production runs.

For even more detail when debugging device-side assertions:

```json
"env": {
    "CUDA_VISIBLE_DEVICES": "0",
    "CUDA_LAUNCH_BLOCKING": "1",
    "TORCH_USE_CUDA_DSA": "1"
}
```

`TORCH_USE_CUDA_DSA` enables device-side assertions in PyTorch, surfacing kernel-internal errors (out-of-bounds indices, etc.) instead of a generic "CUDA error".

## Memory monitoring

### Continuous monitoring

In a side terminal:

```bash
watch -n 0.5 nvidia-smi
```

Updates every 500ms. Useful for spotting which stage causes a memory spike — stage 3 inpainting tends to be the heaviest.

For a focused view that shows your process only:

```bash
watch -n 0.5 "nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits"
```

### Snapshot from within Python

```python
import torch
print(f"GPU {torch.cuda.current_device()}: "
      f"allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB, "
      f"reserved={torch.cuda.memory_reserved() / 1e9:.2f} GB, "
      f"max_allocated={torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
```

`allocated` is what your tensors actually hold. `reserved` is what PyTorch's allocator has grabbed from the driver (can be larger). `max_allocated` is the peak since the last reset (`torch.cuda.reset_peak_memory_stats()` to reset).

Drop a print like this between stages to track when memory grows and never comes back (likely a leak — see [pipeline_scenarios.md](pipeline_scenarios.md) for diagnosis).

## OOM diagnosis

When a stage runs OOM, the simple "lower the batch size" advice doesn't apply because most stages here process video frame-by-frame. The real options are:

1. **Identify the peak tensor.** Add prints of `torch.cuda.memory_allocated()` at several points in the suspect stage. The biggest jump tells you which line allocates the most.

2. **Capture a full memory snapshot.** PyTorch can record every allocation:

   ```python
   torch.cuda.memory._record_memory_history(max_entries=100000)
   # ... run the section that OOMs ...
   torch.cuda.memory._dump_snapshot("memory.pickle")
   ```

   Upload `memory.pickle` to https://pytorch.org/memory_viz to see a flame-graph of allocations over time. Heavy.

3. **Free what you no longer need.** Common in pipelines that load multiple full 4K videos into memory:

   ```python
   del large_tensor_no_longer_needed
   torch.cuda.empty_cache()  # returns reserved memory to the driver
   ```

   This codebase already does this in several places (`del warped_4k, mask_binary` after fusion); look for spots where a big intermediate variable hangs around.

4. **Pin to a specific GPU.** If your server has both an H100 (lots of memory) and a smaller card, accidentally using the smaller one causes OOM where the H100 would have been fine. See "Multi-GPU selection" below.

5. **Offload to CPU between stages.** When a stage is GPU-heavy but the result is small, moving it to CPU frees GPU memory for the next stage:

   ```python
   depth_4k = depth_model.predict(frames).cpu().numpy()  # not GPU torch
   ```

## Tensor inspection in the debugger

VS Code's hover-on-variable and Watch panel work for most types but can be slow or unreliable for GPU tensors. A few patterns to work around this.

### Move to CPU before inspecting

When paused at a breakpoint, the Debug Console:

```python
> some_gpu_tensor.shape
torch.Size([1, 3, 2160, 3840])

> some_gpu_tensor.dtype
torch.float32

> some_gpu_tensor[0, 0, 1080, 2950].item()
0.5421

> some_gpu_tensor.cpu().numpy().shape
(1, 3, 2160, 3840)
```

`.item()` extracts a single value safely. `.cpu().numpy()` converts the whole tensor to a numpy array that VS Code's tools handle better. Avoid hovering over a large GPU tensor in the editor — VS Code may try to fetch the whole thing.

### Sample without copying the whole array

For a 4K video tensor, looking at every pixel is wasteful. Slice first:

```python
> some_4k_frame[1000:1010, 1500:1510].cpu().numpy()
```

Returns a 10x10 patch you can actually read.

### Statistics instead of values

When the tensor's actual values don't matter as much as its overall shape:

```python
> some_tensor.min().item(), some_tensor.max().item(), some_tensor.mean().item()
(0.0, 1.0, 0.4521)

> (some_mask > 0.5).float().mean().item()  # hole ratio
0.1094
```

The Watch panel can hold these expressions and reevaluate them automatically as you step.

### Convert intermediate tensors to images

When debugging a mask or weight calculation:

```python
import cv2
cv2.imwrite("/tmp/debug_mask.png", (some_mask.cpu().numpy() * 255).astype(np.uint8))
```

Then open `/tmp/debug_mask.png` in VS Code (right-click → Reveal in Explorer). Much faster than mentally reconstructing a 4K binary array from numeric output.

## Multi-GPU selection (the H100 + TITAN Xp case)

If your server has multiple GPUs and you only want stereocrafter-4K to use one of them, set `CUDA_VISIBLE_DEVICES` BEFORE Python imports torch:

```json
"env": {
    "CUDA_VISIBLE_DEVICES": "0"
}
```

`0` is the first GPU in `nvidia-smi`'s listing. With this, torch only sees one device; `torch.cuda.device_count()` returns 1.

In shell:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_hires_fusion.sh video.mp4 ...
```

Why this matters for this repo specifically: some dependencies (gsplat, certain SVD components) were compiled for sm_86 (RTX 3090) but not sm_61 (TITAN Xp). Letting them see both GPUs can cause cryptic kernel-launch failures when they try to use the older card. Forcing visibility to just the H100 (or whichever modern card) avoids that.

To check the architecture of an installed extension:

```bash
python -c "import torch; print(torch.cuda.get_device_capability(0))"
```

Returns e.g. `(9, 0)` for H100 (sm_90), `(8, 6)` for RTX 3090, `(6, 1)` for TITAN Xp.

If the H100 is sm_90 and a CUDA extension was built with `TORCH_CUDA_ARCH_LIST="8.6"`, it will fail to launch. Rebuild with:

```bash
TORCH_CUDA_ARCH_LIST="9.0" pip install <extension> --no-build-isolation
```

Or be permissive: `TORCH_CUDA_ARCH_LIST="8.6;9.0"` to build for both.

## NaN / Inf detection

Stage 3 inpainting and some stage 4-6 ops can introduce NaN or Inf, which then propagate silently through subsequent ops until they show up as black or garbage output frames. To catch them at the source:

```python
import torch

# Globally enable anomaly detection (slow; debug-only)
torch.autograd.set_detect_anomaly(True)
```

This raises an exception the moment a NaN/Inf is produced in any backward pass, with a stack trace pointing at the originating op. The forward-only equivalent for a specific tensor:

```python
assert torch.isfinite(some_tensor).all(), "NaN/Inf appeared"
```

For quick triage, add at suspicious points:

```python
print(f"check: any_nan={torch.isnan(t).any().item()}, "
      f"any_inf={torch.isinf(t).any().item()}, "
      f"min={t.min().item()}, max={t.max().item()}")
```

When the issue is downstream (NaN appears later), bisect by adding these checks at successive points until you find the first one that fails.

## cuDNN / cuBLAS nondeterminism

Some ops in PyTorch (convolutions, matmul with TF32) are nondeterministic by default — the same input can produce slightly different output between runs. This is rarely a real bug but does mean that when you're comparing two runs (e.g. with and without a code change), small numeric differences may not be caused by your change.

To rule this out:

```python
import torch
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

May require setting `CUBLAS_WORKSPACE_CONFIG=:4096:8` in env (for CUDA 10.2+). Slower; debug-only.

After enabling, two runs should produce bit-identical output on the same GPU. If they still differ, the nondeterminism is somewhere else (input shuffle, missing seed for `torch.randn`, etc.) — search for `np.random.default_rng()` or `torch.rand` calls without seeds.

Next: see [`pipeline_scenarios.md`](pipeline_scenarios.md) for stereocrafter-4K-specific debugging recipes.
