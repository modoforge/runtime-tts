"""``clone`` subcommand — emit a stateless voice config JSON.

Copies the supplied reference audio into ``--artifact-dir`` and writes
a single JSON envelope to stdout describing the materialized voice.
"""

from __future__ import annotations

import argparse
import shutil
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_chatterbox_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_chatterbox_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "clone")


def run(args: argparse.Namespace) -> int:
    reference_audio = require_file(args.reference_audio, "--reference-audio")
    artifact_dir = require_absolute(args.artifact_dir, "--artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    audio_out = artifact_dir / "reference.wav"
    shutil.copyfile(reference_audio, audio_out)

    payload: dict[str, object] = {
        "reference-audio": audio_out.relative_to(artifact_dir).as_posix(),
    }
    if args.language is not None:
        payload["language"] = args.language

    sys.stdout.write(voice_descriptor_line("reference-zero-shot", payload, model=args.model))
    return 0
