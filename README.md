# ComfyUI AIMDO MultiGPU Compat

A small ComfyUI prestartup compatibility shim for **Dynamic VRAM / comfy-aimdo on multi-GPU NVIDIA systems**.

It targets setups where ComfyUI initializes AIMDO for only one CUDA device while MultiGPU loaders later place CLIP, LLM, or other models on another GPU.

## What it does

- Does **not** modify `ComfyUI/main.py` or other core files.
- Does **not** initialize CUDA itself during prestartup.
- Detects visible NVIDIA GPUs from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`.
- Wraps `comfy_aimdo.control.init_device()` and `init_devices()`.
- If ComfyUI requests AIMDO initialization for only one device while multiple GPUs are visible, expands that request to all visible logical CUDA devices.
- If a newer ComfyUI already initializes all devices correctly, the request passes through unchanged.
- Preserves extra VRAM headroom requested for the primary device.

## Install

Clone or extract the repository into:

```text
ComfyUI/custom_nodes/ComfyUI-AIMDO-MultiGPU-Compat/
```

Restart ComfyUI with Dynamic VRAM enabled.

Expected startup log on a two-GPU machine:

```text
[AIMDO MultiGPU Compat] installed; visible logical CUDA devices=[0, 1]
```

On affected ComfyUI builds you may also see:

```text
[AIMDO MultiGPU Compat] expanding AIMDO init [...] -> [0, 1]
```

## Optional device override

If automatic detection is wrong, set:

```text
AIMDO_MULTIGPU_DEVICES=0,1
```

before launching ComfyUI.

The values are **logical CUDA indices as visible to the process**.

## Why prestartup?

AIMDO's library hook needs to be present before the relevant runtime initialization occurs, while actual device initialization must remain under ComfyUI's control.

This extension therefore only wraps the later AIMDO device-init calls and leaves ComfyUI's normal CUDA initialization order intact.

## When you do not need it

If your current ComfyUI/comfy-aimdo build already initializes all visible GPUs correctly, the shim should behave as a transparent pass-through. In that case it is optional.

## Removal

Delete the `ComfyUI-AIMDO-MultiGPU-Compat` folder and restart ComfyUI. No files outside the extension directory are modified.
