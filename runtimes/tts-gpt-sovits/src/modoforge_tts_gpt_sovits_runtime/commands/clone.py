"""``clone`` subcommand — emit a stateless GPT-SoVITS voice config JSON."""

from __future__ import annotations

import argparse
import shutil
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_gpt_sovits_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_gpt_sovits_runtime.errors import InvalidArgumentError
from modoforge_tts_gpt_sovits_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "clone")


def run(args: argparse.Namespace) -> int:
    gpt_model = require_file(args.gpt_model, "--gpt-model")
    sovits_model = require_file(args.sovits_model, "--sovits-model")
    reference_audio = require_file(args.reference_audio, "--reference-audio")
    reference_text = (args.reference_text or "").strip()
    if not reference_text:
        raise InvalidArgumentError("--reference-text must not be empty")

    artifact_dir = require_absolute(args.artifact_dir, "--artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    audio_out = artifact_dir / "reference.wav"
    shutil.copyfile(reference_audio, audio_out)

    payload: dict[str, object] = {
        "reference-audio": audio_out.relative_to(artifact_dir).as_posix(),
        "reference-text": reference_text,
        "reference-language": args.reference_language,
    }

    sys.stdout.write(voice_descriptor_line("freeze-file", payload, **{
        "gpt-model": str(gpt_model.resolve()),
        "sovits-model": str(sovits_model.resolve()),
    }))
    return 0
