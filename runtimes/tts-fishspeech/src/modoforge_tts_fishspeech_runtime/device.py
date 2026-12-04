"""Runtime-local device selection for Fish Speech."""

from __future__ import annotations

from modoforge_runtime_common.device import resolve_device as resolve_runtime_device
from modoforge_tts_fishspeech_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu", "cuda", "mps"})


def resolve_device(requested: str | None) -> str:
    try:
        return resolve_runtime_device(requested, SUPPORTED_DEVICES)
    except (RuntimeError, ValueError) as exc:
        raise InvalidArgumentError(str(exc), reason="device_unavailable") from exc


__all__ = ["SUPPORTED_DEVICES", "resolve_device"]
