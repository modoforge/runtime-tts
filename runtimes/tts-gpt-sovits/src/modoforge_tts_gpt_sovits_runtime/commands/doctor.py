"""``doctor`` subcommand — environment health-check."""

from __future__ import annotations

import argparse
import platform
import shutil
import sys

from modoforge_tts_gpt_sovits_runtime.runtime import (
    RUNTIME,
    gpt_sovits_pretrained_dir,
    gpt_sovits_source_root,
)
from modoforge_tts_gpt_sovits_runtime.providers import get_tts_provider


def check_environment(args: argparse.Namespace) -> None:
    print(f"python {sys.version.split()[0]} on {platform.platform()}")

    ffmpeg_path = shutil.which("ffmpeg")
    print(f"ffmpeg: {ffmpeg_path or 'NOT FOUND on PATH'}")

    print("torch:")
    try:
        import torch  # type: ignore

        print(f"  version: {torch.__version__}")
        print(f"  cuda available: {bool(torch.cuda.is_available())}")
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        print(f"  mps available: {mps_ok}")
    except (ImportError, OSError) as exc:
        print(f"  unavailable ({exc.__class__.__name__})")

    print(f"third_party/GPT-SoVITS: {_dir_status(gpt_sovits_source_root())}")
    if not args.environment_only:
        print(f"models/tts_gpt_sovits/pretrained: {_dir_status(gpt_sovits_pretrained_dir())}")
    print(f"models dir: {RUNTIME.models_root}")


def check_tts_providers(_args: argparse.Namespace) -> None:
    print("tts providers:")
    for name in RUNTIME.provider_names(kind="tts"):
        ok, message = get_tts_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


def _dir_status(path) -> str:
    return f"OK ({path})" if path.is_dir() else f"MISSING ({path})"


CHECKS = (check_environment, check_tts_providers)


__all__ = ["CHECKS"]
