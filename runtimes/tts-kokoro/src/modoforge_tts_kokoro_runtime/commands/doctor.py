"""``doctor`` subcommand — environment health-check."""

from __future__ import annotations

import argparse
import platform
import shutil
import sys

from modoforge_tts_kokoro_runtime.providers import get_tts_provider
from modoforge_tts_kokoro_runtime.providers.kokoro import _bundled_espeak_status
from modoforge_tts_kokoro_runtime.runtime import RUNTIME


def check_environment(_args: argparse.Namespace) -> None:
    print(f"python {sys.version.split()[0]} on {platform.platform()}")

    print(f"ffmpeg: {shutil.which('ffmpeg') or 'NOT FOUND on PATH'}")
    espeak_ok, espeak_message = _bundled_espeak_status()
    print(f"espeak-ng: {'OK' if espeak_ok else 'MISSING'} ({espeak_message})")

    print("torch:")
    try:
        import torch  # type: ignore

        print(f"  version: {torch.__version__}")
        print(f"  cuda: {torch.cuda.is_available()}")
        mps = getattr(torch.backends, "mps", None)
        print(f"  mps: {bool(mps and mps.is_available())}")
    except ImportError as exc:
        print(f"  unavailable ({exc.__class__.__name__})")

    print(f"models dir: {RUNTIME.models_root}")


def check_tts_providers(_args: argparse.Namespace) -> None:
    print("tts providers:")
    for name in RUNTIME.provider_names(kind="tts"):
        ok, message = get_tts_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (check_environment, check_tts_providers)


__all__ = ["CHECKS"]
