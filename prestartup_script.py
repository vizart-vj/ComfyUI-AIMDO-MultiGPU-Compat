"""ComfyUI AIMDO Multi-GPU compatibility shim.

Runs as a ComfyUI prestartup script, before torch is imported by core ComfyUI.
It does NOT initialize CUDA itself. Instead it wraps comfy_aimdo.control's
single-device initialization so older ComfyUI versions initialize AIMDO for
all visible CUDA devices when Dynamic VRAM starts.

Once ComfyUI itself calls init_devices() with multiple devices, the wrapper is
a transparent pass-through.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import Iterable

PREFIX = "[AIMDO MultiGPU Compat]"


def _env_override() -> list[int] | None:
    raw = os.environ.get("AIMDO_MULTIGPU_DEVICES", "").strip()
    if not raw:
        return None
    out: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            out.append(int(item))
        except ValueError:
            logging.warning("%s ignoring invalid AIMDO_MULTIGPU_DEVICES item %r", PREFIX, item)
    return sorted(set(out)) or None


def _visible_devices_from_env() -> list[int] | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    raw = raw.strip()
    if not raw or raw == "-1":
        return []
    # CUDA_VISIBLE_DEVICES remaps selected physical devices to logical 0..N-1.
    # AIMDO receives logical CUDA indices, so only the count matters here.
    entries = [x.strip() for x in raw.split(",") if x.strip()]
    return list(range(len(entries)))


def _visible_devices_from_nvidia_smi() -> list[int] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    ids: list[int] = []
    for line in proc.stdout.splitlines():
        match = re.search(r"\d+", line)
        if match:
            ids.append(int(match.group(0)))
    # With no CUDA_VISIBLE_DEVICES remap, CUDA logical indices follow the
    # visible device enumeration. Use a dense logical range for robustness.
    return list(range(len(ids))) if ids else None


def _detect_devices() -> list[int]:
    override = _env_override()
    if override is not None:
        return override
    env_devices = _visible_devices_from_env()
    if env_devices is not None:
        return env_devices
    smi_devices = _visible_devices_from_nvidia_smi()
    if smi_devices is not None:
        return smi_devices
    # Conservative fallback: do not invent a second GPU if detection fails.
    return [0]


def _device_id(spec) -> int:
    if isinstance(spec, tuple):
        return int(spec[0])
    return int(spec)


def _headroom(spec) -> int:
    if isinstance(spec, tuple) and len(spec) >= 2:
        return int(spec[1])
    return 0


def _expand_specs(requested: Iterable, visible: list[int]):
    requested = list(requested)
    if len(visible) <= 1 or len(requested) != 1:
        return requested

    only = requested[0]
    requested_id = _device_id(only)
    requested_headroom = _headroom(only)
    if requested_id not in visible:
        visible = sorted(set(visible + [requested_id]))

    # Preserve any headroom core requested for its primary device; additional
    # devices get zero extra headroom unless ComfyUI explicitly supplies them.
    if requested_headroom:
        return [
            (idx, requested_headroom if idx == requested_id else 0)
            for idx in visible
        ]
    return list(visible)


def _install():
    try:
        import comfy_aimdo.control as control
    except Exception as exc:
        logging.info("%s comfy_aimdo unavailable; shim inactive (%s)", PREFIX, exc)
        return

    if getattr(control, "_aimdo_multigpu_compat_installed", False):
        return

    original_init_devices = getattr(control, "init_devices", None)
    original_init_device = getattr(control, "init_device", None)
    if not callable(original_init_devices):
        logging.warning("%s this comfy_aimdo has no init_devices(); shim inactive", PREFIX)
        return

    visible = _detect_devices()

    def compat_init_devices(device_ids):
        requested = list(device_ids)
        expanded = _expand_specs(requested, visible)
        if expanded != requested:
            logging.info(
                "%s expanding AIMDO init %s -> %s",
                PREFIX,
                requested,
                expanded,
            )
        return original_init_devices(expanded)

    def compat_init_device(device_id, extra_vram_headroom=0):
        spec = (device_id, extra_vram_headroom) if extra_vram_headroom else device_id
        expanded = _expand_specs([spec], visible)
        if len(expanded) > 1:
            logging.info(
                "%s redirecting single-device AIMDO init cuda:%s -> %s",
                PREFIX,
                device_id,
                expanded,
            )
            try:
                return original_init_devices(expanded)
            except TypeError:
                # Compatibility with older AIMDO protocols that don't accept
                # (device, headroom) tuples.
                return original_init_devices([_device_id(x) for x in expanded])
        if callable(original_init_device):
            return original_init_device(device_id, extra_vram_headroom)
        return original_init_devices(expanded)

    control.init_devices = compat_init_devices
    control.init_device = compat_init_device
    control._aimdo_multigpu_compat_installed = True
    control._aimdo_multigpu_compat_visible_devices = tuple(visible)

    if len(visible) > 1:
        logging.info(
            "%s installed; visible logical CUDA devices=%s. "
            "AIMDO single-device initialization will be expanded automatically.",
            PREFIX,
            visible,
        )
    else:
        logging.info(
            "%s installed, but only one visible CUDA device was detected: %s",
            PREFIX,
            visible,
        )


_install()
