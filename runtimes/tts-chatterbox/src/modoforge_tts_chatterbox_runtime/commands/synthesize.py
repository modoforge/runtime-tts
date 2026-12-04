"""``synthesize`` subcommand.

CLI flags are registered from the runtime parameter declarations.
Chatterbox-style providers consume generation knobs as direct keyword
arguments, so this command forwards values 1:1.
"""

from __future__ import annotations

import argparse

from modoforge_tts_chatterbox_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_chatterbox_runtime.errors import InvalidArgumentError
from modoforge_tts_chatterbox_runtime.providers import get_tts_provider
from modoforge_tts_chatterbox_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize")


def run(args: argparse.Namespace) -> int:
    text = args.input
    if not text.strip():
        raise InvalidArgumentError("--input must not be empty")

    output = require_absolute(args.output, "--output")

    reference_audio = (
        require_file(args.reference_audio, "--reference-audio")
        if args.reference_audio else None
    )
    provider = get_tts_provider(args.provider)
    provider.preload(
        model=args.model,
        device=args.device,
        load_options={"multilingual_t3_model": args.multilingual_t3_model},
    )
    provider.synthesize(
        text=text,
        output=output,
        reference_audio=reference_audio,
        language=args.language,
        sample_rate=args.sample_rate,
        exaggeration=args.exaggeration,
        cfg_weight=args.cfg_weight,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        min_p=args.min_p,
        top_p=args.top_p,
        top_k=args.top_k,
        norm_loudness=args.norm_loudness,
        seed=args.seed,
    )
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0
