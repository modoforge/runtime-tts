"""Shared CLI helpers."""

from __future__ import annotations

import json

from modoforge_runtime_common.cli_helpers import make_path_validators
from modoforge_tts_voxcpm_runtime.errors import InvalidArgumentError


require_absolute, require_file, optional_file = make_path_validators(
    InvalidArgumentError
)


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