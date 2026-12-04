"""``design`` subcommand for the Kokoro runtime.

Freezes a preset/blend voice config into ``voice.pt`` and emits a
stateless descriptor to stdout.
"""

from __future__ import annotations

import argparse
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_kokoro_runtime.commands._paths import require_absolute
from modoforge_tts_kokoro_runtime.errors import InvalidArgumentError
from modoforge_tts_kokoro_runtime.providers import get_tts_provider
from modoforge_tts_kokoro_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "design")


def run(args: argparse.Namespace) -> int:
    if not args.voice and not args.blend:
        raise InvalidArgumentError("--voice or --blend is required")
    if args.voice and args.blend:
        raise InvalidArgumentError("--voice and --blend are mutually exclusive")

    artifact_dir = require_absolute(args.artifact_dir, "--artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    provider = get_tts_provider(args.provider)
    voice_file = artifact_dir / "voice.pt"
    provider.freeze_voice(
        model=args.model,
        device=args.device,
        voice=args.voice,
        blend=args.blend,
        output=voice_file,
    )
    if not voice_file.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write voice profile to {voice_file}"
        )

    payload: dict[str, object] = {
        "voice-file": voice_file.relative_to(artifact_dir).as_posix(),
    }
    if args.language is not None:
        payload["language"] = args.language

    sys.stdout.write(voice_descriptor_line("freeze-file", payload, model=args.model))
    return 0
