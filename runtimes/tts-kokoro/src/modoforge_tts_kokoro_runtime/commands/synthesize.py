"""``synthesize`` subcommand for the Kokoro runtime.

Knobs marked with ``engine_options_key`` flow through the ``engine_options``
mapping consumed by ``KokoroProvider.synthesize``.
"""

from __future__ import annotations

import argparse
from typing import Any

from modoforge_runtime_common.params import dest_of
from modoforge_tts_kokoro_runtime.commands._paths import require_absolute
from modoforge_tts_kokoro_runtime.errors import InvalidArgumentError
from modoforge_tts_kokoro_runtime.providers import get_tts_provider
from modoforge_tts_kokoro_runtime.providers.kokoro import _ENGINE_OPTION_KEYS
from modoforge_tts_kokoro_runtime.runtime import RUNTIME


_LOAD_OPTION_KEYS = {"vocab_config", "espeak_lib", "espeak_data"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize")


def run(args: argparse.Namespace) -> int:
    text = args.input
    if not text.strip():
        raise InvalidArgumentError("--input must not be empty")

    output = require_absolute(args.output, "--output")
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
        voice=args.voice,
        language=args.language,
        sample_rate=args.sample_rate,
        speed=args.speed,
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
    """Forward registry-declared engine options after path validation."""
    load_options: dict[str, Any] = {}
    synth_options: dict[str, Any] = {}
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
            value = str(require_absolute(value, f"--{spec.key}"))
        target = load_options if spec.engine_options_key in _LOAD_OPTION_KEYS else synth_options
        target[spec.engine_options_key] = value
    # Defensive: only forward keys the provider declares.
    return load_options, {k: v for k, v in synth_options.items() if k in _ENGINE_OPTION_KEYS}
