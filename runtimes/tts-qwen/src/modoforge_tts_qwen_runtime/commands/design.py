"""``design`` subcommand — emit a stateless Qwen3-TTS VoiceDesign config.

Reads the inline design prompt from ``--instructions``, inspects the
target model to confirm whether it is a CustomVoice or VoiceDesign
checkpoint, and writes a single JSON envelope describing the design.
"""

from __future__ import annotations

import argparse
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_qwen_runtime.commands._common import require_absolute
from modoforge_tts_qwen_runtime.errors import InvalidArgumentError
from modoforge_tts_qwen_runtime.manifest import DEFAULT_VOICE
from modoforge_tts_qwen_runtime.providers import get_tts_provider
from modoforge_tts_qwen_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "design")


def run(args: argparse.Namespace) -> int:
    instructions = args.instructions.strip()
    if not instructions:
        raise InvalidArgumentError("--instructions must not be empty")

    artifact_dir = require_absolute(args.artifact_dir, "artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    provider = get_tts_provider(args.provider)
    inspection = provider.inspect_model(
        model=args.model,
        device=args.device,
        dtype="auto",
        attn_implementation=None,
    )
    kind = str(inspection.get("kind") or "")
    speakers = [str(s) for s in inspection.get("speakers") or []]

    voice: str | None = None
    if kind == "custom_voice":
        voice = args.voice or DEFAULT_VOICE
        if speakers and voice not in speakers:
            known = ", ".join(speakers)
            raise InvalidArgumentError(
                f"voice {voice!r} is not supported by CustomVoice model "
                f"{args.model!r}; known voices: {known}"
            )
    elif kind == "voice_design":
        if args.voice is not None:
            raise InvalidArgumentError(
                "--voice is only valid for Qwen CustomVoice models, not VoiceDesign"
            )
    else:
        raise InvalidArgumentError(
            f"qwen design only supports CustomVoice or VoiceDesign models, got {kind!r}"
        )

    payload: dict[str, object] = {
        "instructions": instructions,
        "language": args.language,
    }
    if voice is not None:
        payload["voice"] = voice
    sys.stdout.write(voice_descriptor_line("instruction-zero-shot", payload, model=args.model))
    return 0
