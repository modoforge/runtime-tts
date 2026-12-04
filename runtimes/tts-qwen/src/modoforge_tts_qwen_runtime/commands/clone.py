"""``clone`` subcommand — emit a stateless Qwen3-TTS Base voice config.

Generates the ``.pt`` voice prompt artifact via the provider and writes a
single JSON envelope to stdout describing the materialized voice. Nothing
is persisted outside ``--artifact-dir``.
"""

from __future__ import annotations

import argparse
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_qwen_runtime.commands._common import (
    require_absolute,
    require_file,
)
from modoforge_tts_qwen_runtime.errors import InvalidArgumentError
from modoforge_tts_qwen_runtime.providers import get_tts_provider
from modoforge_tts_qwen_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "clone")


def run(args: argparse.Namespace) -> int:
    reference_audio = require_file(args.reference_audio, "reference-audio")
    reference_text: str | None = None
    if args.reference_text:
        reference_text = args.reference_text.strip() or None

    artifact_dir = require_absolute(args.artifact_dir, "artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = artifact_dir / "voice.pt"

    get_tts_provider(args.provider).create_voice_prompt(
        model=args.model,
        device=args.device,
        reference_audio=reference_audio,
        reference_text=reference_text,
        x_vector_only=args.x_vector_only,
        output=prompt_path,
    )
    if not prompt_path.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write voice prompt to {prompt_path}"
        )

    payload: dict[str, object] = {
        "voice-file": prompt_path.relative_to(artifact_dir).as_posix(),
    }
    if args.language is not None:
        payload["language"] = args.language
    if args.x_vector_only:
        payload["x-vector-only"] = True

    sys.stdout.write(voice_descriptor_line("freeze-file", payload, model=args.model))
    return 0
