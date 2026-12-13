"""Test fixtures and environment isolation for modoforge-tts-kokoro-runtime."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

_ISOLATED_ENV_PREFIXES = ("MODOFORGE_", "HF_", "TORCH_")
_ISOLATED_ENV_KEYS = frozenset({
    "HUGGINGFACE_HUB_CACHE",
    "MODELSCOPE_CACHE",
    "XDG_CACHE_HOME",
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "PHONEMIZER_ESPEAK_LIBRARY",
    "ESPEAK_DATA_PATH",
})


def _is_isolated_env(key: str) -> bool:
    return key.startswith(_ISOLATED_ENV_PREFIXES) or key in _ISOLATED_ENV_KEYS


@pytest.fixture(autouse=True)
def _isolate_runtime_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[None]:
    for key in list(os.environ):
        if _is_isolated_env(key):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))
    try:
        yield
    finally:
        for key in list(os.environ):
            if _is_isolated_env(key):
                os.environ.pop(key, None)
