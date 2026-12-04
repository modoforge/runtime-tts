"""Registered GPT-SoVITS runtime assembled from modular declarations."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_tts_gpt_sovits_runtime.manifest import PROVIDERS
from modoforge_tts_gpt_sovits_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="tts-gpt-sovits",
    package=__package__,
    description="Standalone local GPT-SoVITS v4 TTS runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def gpt_sovits_models_dir() -> Path:
    return RUNTIME.models_root / "v4"


def gpt_sovits_pretrained_dir() -> Path:
    return RUNTIME.models_root / "pretrained"


def gpt_sovits_source_root() -> Path:
    return RUNTIME.third_party_root / "GPT-SoVITS"


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    hf_root = cache_root / "huggingface"
    hf_hub_root = hf_root / "hub"
    pretrained = gpt_sovits_pretrained_dir()
    runtime_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_hub_root),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub_root),
        "TORCH_HOME": str(cache_root / "torch"),
        "MODELSCOPE_CACHE": str(cache_root / "modelscope"),
        "GPT_SOVITS_PRETRAINED_DIR": str(pretrained),
    }
    for key, value in runtime_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    gpt_sovits_models_dir().mkdir(parents=True, exist_ok=True)

    source_root = gpt_sovits_source_root()
    if not source_root.is_dir():
        return
    upstream_pretrained = source_root / "GPT_SoVITS" / "pretrained_models"
    if not upstream_pretrained.exists():
        upstream_pretrained.parent.mkdir(parents=True, exist_ok=True)
        upstream_pretrained.symlink_to(pretrained, target_is_directory=True)
    elif upstream_pretrained.is_dir() and not upstream_pretrained.is_symlink():
        for source in pretrained.iterdir():
            target = upstream_pretrained / source.name
            if not target.exists():
                target.symlink_to(source, target_is_directory=source.is_dir())

    os.chdir(source_root)
    for entry in (
        source_root,
        source_root / "GPT_SoVITS",
        source_root / "GPT_SoVITS" / "eres2net",
    ):
        entry_str = str(entry)
        if entry.is_dir() and entry_str not in sys.path:
            sys.path.insert(0, entry_str)


__all__ = [
    "RUNTIME",
    "configure_runtime_environment",
    "gpt_sovits_models_dir",
    "gpt_sovits_pretrained_dir",
    "gpt_sovits_source_root",
]
