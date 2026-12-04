"""Shared CLI helpers."""

from __future__ import annotations

import json
from pathlib import Path

from modoforge_tts_qwen_runtime.errors import InvalidArgumentError


def require_absolute(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise InvalidArgumentError(f"--{label} must be an absolute path: {value}")
    return path


def require_file(value: str, label: str) -> Path:
    path = require_absolute(value, label)
    if not path.is_file():
        raise InvalidArgumentError(f"--{label} does not exist: {path}")
    return path


def optional_file(value: str | None, label: str) -> Path | None:
    if not value:
        return None
    return require_file(value, label)


def optional_text_file(value: str | None, label: str) -> str | None:
    path = optional_file(value, label)
    if path is None:
        return None
    return path.read_text(encoding="utf-8")


def parse_kv_pairs(values: list[str] | None) -> dict:
    result: dict[str, object] = {}
    for item in values or []:
        if "=" not in item:
            raise InvalidArgumentError(f"expected KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip().replace("-", "_")
        if not key:
            raise InvalidArgumentError(f"empty key in {item!r}")
        try:
            result[key] = json.loads(raw)
        except json.JSONDecodeError:
            result[key] = raw
    return result