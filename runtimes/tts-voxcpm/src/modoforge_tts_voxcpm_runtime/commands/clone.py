"""``clone`` subcommand — emit a stateless VoxCPM reference voice config."""

from __future__ import annotations

import argparse
import shutil
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_voxcpm_runtime.commands._common import (
    require_absolute,
    require_file,
)
from modoforge_tts_voxcpm_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "clone")


def run(args: argparse.Namespace) -> int:
    reference_audio = require_file(args.reference_audio, "reference-audio")
    reference_text: str | None = None
    if args.reference_text:
        reference_text = args.reference_text.strip() or None

    artifact_dir = require_absolute(args.artifact_dir, "artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    audio_out = artifact_dir / "reference.wav"
    shutil.copyfile(reference_audio, audio_out)

    payload: dict[str, object] = {
        "reference-audio": audio_out.relative_to(artifact_dir).as_posix(),
    }
    if reference_text:
        payload["reference-text"] = reference_text
        payload["prompt-audio"] = audio_out.relative_to(artifact_dir).as_posix()
        payload["prompt-text"] = reference_text
    if args.language is not None:
        payload["language"] = args.language

    sys.stdout.write(voice_descriptor_line("reference-zero-shot", payload, model=args.model))
    return 0
