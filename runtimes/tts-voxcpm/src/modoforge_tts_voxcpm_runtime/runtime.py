"""Registered VoxCPM runtime assembled from modular declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_tts_voxcpm_runtime.manifest import PROVIDERS
from modoforge_tts_voxcpm_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="tts-voxcpm",
    package=__package__,
    description="Standalone local VoxCPM runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def voxcpm_model_dir(model: str) -> Path:
    return RUNTIME.models_root / model.replace("/", "--")


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    hf_root = cache_root / "huggingface"
    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_root / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf_root / "hub"),
        "TORCH_HOME": str(cache_root / "torch"),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


__all__ = ["RUNTIME", "configure_runtime_environment", "voxcpm_model_dir"]
