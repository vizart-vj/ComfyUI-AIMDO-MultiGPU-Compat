# Changelog

## v0.1.0

- Initial public release.
- Detects visible logical CUDA devices from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`.
- Expands single-device AIMDO initialization to all visible GPUs when needed.
- Preserves requested headroom for the primary device.
- Supports `AIMDO_MULTIGPU_DEVICES` manual override.
- Does not patch ComfyUI core files.
