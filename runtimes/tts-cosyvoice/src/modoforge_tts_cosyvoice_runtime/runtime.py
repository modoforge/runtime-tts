"""Registered CosyVoice runtime assembled from modular declarations."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_tts_cosyvoice_runtime.manifest import PROVIDERS
from modoforge_tts_cosyvoice_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="tts-cosyvoice",
    package=__package__,
    description="Standalone local CosyVoice TTS runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def cosyvoice_source_root() -> Path:
    return RUNTIME.third_party_root / "CosyVoice"


def matcha_tts_root() -> Path:
    return RUNTIME.third_party_root / "Matcha-TTS"


def cosyvoice_models_dir() -> Path:
    return RUNTIME.models_root / "cosyvoice"


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "TORCH_HOME": str(cache_root / "torch"),
        "MODELSCOPE_CACHE": str(cache_root / "modelscope"),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    cosyvoice_models_dir().mkdir(parents=True, exist_ok=True)

    for extra_path in (cosyvoice_source_root(), matcha_tts_root()):
        path_str = str(extra_path)
        if extra_path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)


__all__ = [
    "RUNTIME", "configure_runtime_environment",
    "cosyvoice_models_dir", "cosyvoice_source_root", "matcha_tts_root",
]
