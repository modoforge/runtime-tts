"""Registered Qwen TTS runtime assembled from modular declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_tts_qwen_runtime.manifest import PROVIDERS
from modoforge_tts_qwen_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="tts-qwen",
    package=__package__,
    description="Standalone local Qwen3-TTS runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def qwen_model_dir(model: str) -> Path:
    return RUNTIME.models_root / model.replace("/", "--")


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    torch_root = cache_root / "torch"
    hf_root = cache_root / "huggingface"
    hf_hub_root = hf_root / "hub"
    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_hub_root),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub_root),
        "TORCH_HOME": str(torch_root),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


__all__ = ["RUNTIME", "configure_runtime_environment", "qwen_model_dir"]
