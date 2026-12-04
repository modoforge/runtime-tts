"""``doctor`` subcommand environment checks."""

from __future__ import annotations

import argparse
import shutil

from modoforge_tts_chatterbox_runtime.providers import get_tts_provider
from modoforge_tts_chatterbox_runtime.runtime import RUNTIME


def check_runtime_dependencies(_args: argparse.Namespace) -> None:
    print(f"ffmpeg: {shutil.which('ffmpeg') or 'NOT FOUND on PATH'}")
    try:
        import torch
    except (ImportError, OSError) as exc:
        print(f"torch: unavailable ({exc.__class__.__name__})")
    else:
        print(f"torch: {torch.__version__}")
        print(f"  cuda available: {bool(torch.cuda.is_available())}")


def check_tts_providers(_args: argparse.Namespace) -> None:
    print(f"models dir: {RUNTIME.models_root}")
    print("tts providers:")
    for name in RUNTIME.provider_names(kind="tts"):
        ok, message = get_tts_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (check_runtime_dependencies, check_tts_providers)


__all__ = ["CHECKS"]
