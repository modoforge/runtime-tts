"""``design`` subcommand — emit a stateless VoxCPM instruction config."""

from __future__ import annotations

import argparse
import sys

from modoforge_runtime_protocol.tts import voice_descriptor_line

from modoforge_tts_voxcpm_runtime.commands._common import require_absolute
from modoforge_tts_voxcpm_runtime.errors import InvalidArgumentError
from modoforge_tts_voxcpm_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "design")


def run(args: argparse.Namespace) -> int:
    instructions = args.instructions.strip()
    if not instructions:
        raise InvalidArgumentError("--instructions must not be empty")

    artifact_dir = require_absolute(args.artifact_dir, "artifact-dir")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
        "instructions": instructions,
        "language": args.language,
    }
    sys.stdout.write(voice_descriptor_line("instruction-zero-shot", payload, model=args.model))
    return 0
