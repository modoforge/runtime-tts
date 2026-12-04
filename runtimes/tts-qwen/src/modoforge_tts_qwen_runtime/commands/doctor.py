"""``doctor`` subcommand — environment health-check."""

from __future__ import annotations

import argparse
from modoforge_tts_qwen_runtime.providers import get_tts_provider
from modoforge_tts_qwen_runtime.runtime import RUNTIME


def check_tts_providers(_args: argparse.Namespace) -> None:
    print(f"models dir: {RUNTIME.models_root}")
    print("tts providers:")
    for name in RUNTIME.provider_names(kind="tts"):
        ok, message = get_tts_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (check_tts_providers,)


__all__ = ["CHECKS"]