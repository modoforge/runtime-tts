"""Runtime-local device and dtype selection for Qwen TTS."""

from __future__ import annotations

from modoforge_runtime_common.device import resolve_device as resolve_runtime_device
from modoforge_tts_qwen_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu", "cuda"})


def resolve_device(requested: str | None) -> str:
    try:
        return resolve_runtime_device(requested, SUPPORTED_DEVICES)
    except (RuntimeError, ValueError) as exc:
        raise InvalidArgumentError(str(exc), reason="device_unavailable") from exc


def resolve_dtype(requested: str | None, device: str) -> str:
    if requested and requested != "auto":
        return requested
    return "bfloat16" if device.startswith("cuda") else "float32"


__all__ = ["SUPPORTED_DEVICES", "resolve_device", "resolve_dtype"]
