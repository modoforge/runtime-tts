"""Runtime-local device selection for Fish Speech."""

from __future__ import annotations

from modoforge_runtime_common.device import resolve_runtime_device

SUPPORTED_DEVICES = frozenset({"cpu", "cuda", "mps"})


def resolve_device(requested: str | None) -> str:
    return resolve_runtime_device(requested, SUPPORTED_DEVICES)


__all__ = ["SUPPORTED_DEVICES", "resolve_device"]
