"""Registered Kokoro runtime assembled from modular declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_tts_kokoro_runtime.manifest import PROVIDERS
from modoforge_tts_kokoro_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="tts-kokoro",
    package=__package__,
    description="Standalone Kokoro-82M native TTS runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def kokoro_model_dir(model: str) -> Path:
    return RUNTIME.models_root / Path(model).name.replace("/", "_")


def configure_runtime_environment() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    cache_root = RUNTIME.models_root / "_cache"
    hf_root = cache_root / "huggingface"
    hf_hub_root = hf_root / "hub"
    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_hub_root),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub_root),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value
    if os.environ.get("MODOFORGE_HF_ENDPOINT") and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = os.environ["MODOFORGE_HF_ENDPOINT"]


__all__ = ["RUNTIME", "configure_runtime_environment", "kokoro_model_dir"]
