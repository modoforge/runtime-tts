"""Registered IndexTTS runtime assembled from modular declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_tts_indextts_runtime.manifest import PROVIDERS
from modoforge_tts_indextts_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="tts-indextts",
    package=__package__,
    description="Standalone IndexTTS and IndexTTS-2 runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def indextts_model_dir(model: str) -> Path:
    return RUNTIME.models_root / Path(model).name.replace("/", "_")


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


__all__ = ["RUNTIME", "configure_runtime_environment", "indextts_model_dir"]
