"""``doctor`` subcommand."""

from __future__ import annotations

import argparse
import platform
import shutil
import sys

from modoforge_tts_fishspeech_runtime.providers import get_tts_provider
from modoforge_tts_fishspeech_runtime.runtime import RUNTIME


def check_environment(_args: argparse.Namespace) -> None:
    print(f"python {sys.version.split()[0]} on {platform.platform()}")
    print(f"ffmpeg: {shutil.which('ffmpeg') or 'NOT FOUND on PATH'}")

    print("torch:")
    try:
        import torch  # type: ignore
        print(f"  version: {torch.__version__}")
        print(f"  cuda available: {bool(torch.cuda.is_available())}")
    except (ImportError, OSError) as exc:
        print(f"  unavailable ({exc.__class__.__name__})")

    print(f"models dir: {RUNTIME.models_root}")


def check_tts_providers(_args: argparse.Namespace) -> None:
    print("tts providers:")
    for name in RUNTIME.provider_names(kind="tts"):
        ok, message = get_tts_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (check_environment, check_tts_providers)


__all__ = ["CHECKS"]
