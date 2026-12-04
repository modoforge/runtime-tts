"""Helpers shared by subcommands that accept ``KEY=VALUE`` pass-through args."""

from __future__ import annotations

import json
from typing import Any, Iterable

from modoforge_tts_cosyvoice_runtime.errors import InvalidArgumentError


def parse_kv_pairs(items: Iterable[str] | None, *, label: str) -> dict[str, Any]:
    """Parse a list of ``KEY=VALUE`` strings into a dict.

    Each VALUE is parsed as JSON when possible (so ``key=2``, ``key=true``,
    ``key=null``, ``key=[1,2]`` round-trip correctly). Anything that fails to
    parse as JSON is preserved verbatim as a string, which lets callers pass
    plain identifiers without quoting.
    """
    result: dict[str, Any] = {}
    for raw in items or ():
        if "=" not in raw:
            raise InvalidArgumentError(
                f"--{label} expects KEY=VALUE, got: {raw!r}"
            )
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise InvalidArgumentError(
                f"--{label} key must be non-empty: {raw!r}"
            )
        if not key.isidentifier():
            raise InvalidArgumentError(
                f"--{label} key must be a Python identifier: {key!r}"
            )
        try:
            parsed: Any = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        result[key] = parsed
    return result
