"""``synthesize`` subcommand for the Fish Speech runtime.

Knobs marked with ``engine_options_key`` flow through the ``engine_options``
mapping consumed by ``FishSpeechProvider.synthesize``.
"""

from __future__ import annotations

import argparse
from typing import Any

from modoforge_runtime_common.cli_helpers import (
    require_absolute,
    require_file,
)
from modoforge_runtime_common.params import dest_of

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_tts_fishspeech_runtime.providers import get_tts_provider
from modoforge_tts_fishspeech_runtime.runtime import RUNTIME

_LOAD_OPTION_KEYS = {"compile", "fp16", "decoder_config_name", "reference_sampling"}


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
    reference_text = (args.reference_text or "").strip() or None

    load_options, engine_options = _collect_engine_options(args)

    provider = get_tts_provider(args.provider)
    provider.preload(
        model=args.model,
        device=args.device,
        load_options=load_options,
    )
    provider.synthesize(
        text=text,
        output=output,
        reference_audio=reference_audio,
        reference_text=reference_text,
        engine_options=engine_options,
    )
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0


def _collect_engine_options(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Forward registry-declared engine options after light validation."""
    load_options: dict[str, Any] = {}
    infer_options: dict[str, Any] = {}
    for spec in RUNTIME.parameters.provider_param_specs("synthesize").values():
        if spec.engine_options_key is None:
            continue
        value = getattr(args, dest_of(spec.key), None)
        if value is None:
            continue
        # store_true flags default to False; do not forward when the user
        # did not explicitly opt-in.
        if spec.action == "store_true" and value is False:
            continue
        if spec.path_like:
            value = str(require_file(value, f"--{spec.key}"))
        target = load_options if spec.engine_options_key in _LOAD_OPTION_KEYS else infer_options
        target[spec.engine_options_key] = value
    return load_options, infer_options
