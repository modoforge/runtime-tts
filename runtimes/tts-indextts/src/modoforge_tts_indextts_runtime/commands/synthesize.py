"""``synthesize`` subcommand for the IndexTTS runtime.

Knobs marked with ``engine_options_key`` flow through the ``engine_options``
mapping consumed by ``IndexTTSProvider.synthesize``.
"""

from __future__ import annotations

import argparse
from typing import Any

from modoforge_runtime_common.params import dest_of
from modoforge_tts_indextts_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_indextts_runtime.errors import InvalidArgumentError
from modoforge_tts_indextts_runtime.providers import get_tts_provider
from modoforge_tts_indextts_runtime.providers.engine import _V1_INIT_KEYS, _V2_INIT_KEYS
from modoforge_tts_indextts_runtime.runtime import RUNTIME


_LOAD_OPTION_KEYS = _V1_INIT_KEYS | _V2_INIT_KEYS


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize")


def run(args: argparse.Namespace) -> int:
    text = args.input
    if not text.strip():
        raise InvalidArgumentError("--input must not be empty")

    output = require_absolute(args.output, "--output")
    reference_audio = (
        require_file(args.reference_audio, "--reference-audio")
        if args.reference_audio
        else None
    )
    if reference_audio is None:
        raise InvalidArgumentError(
            "indextts synthesize requires --reference-audio"
        )

    if args.emo_alpha is not None and not 0.0 <= args.emo_alpha <= 1.0:
        raise InvalidArgumentError("--emo-alpha must be in [0.0, 1.0]")

    load_options, engine_options = _collect_engine_options(args)

    # Special-case: ``--no-do-sample`` (store_true) maps onto
    # ``do_sample=False`` in the provider's generation kwargs. The flag is
    # only forwarded when the user opted in explicitly.
    if getattr(args, "no_do_sample", False):
        engine_options["do_sample"] = False

    # ``--emo-text`` requires ``--use-emo-text`` to ensure the
    # caller is aware that text-driven emotion guidance overrides voice
    # cloning fidelity. Auto-imply when ``--emo-text`` was supplied alone.
    if engine_options.get("emo_text") and not engine_options.get("use_emo_text"):
        engine_options["use_emo_text"] = True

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
        emotion=(args.emotion or None),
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
        if spec.key == "emo-vector":
            value = _parse_emo_vector(str(value))
        target = load_options if spec.engine_options_key in _LOAD_OPTION_KEYS else infer_options
        target[spec.engine_options_key] = value
    return load_options, infer_options


def _parse_emo_vector(raw: str) -> list[float]:
    """Parse the comma-separated 8-D emotion vector.

    Accepts plain numbers separated by ``,`` (whitespace tolerated). Each
    component must be a finite float within ``[0.0, 1.0]``.
    """
    parts = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
    if len(parts) != 8:
        raise InvalidArgumentError(
            f"--{RUNTIME.parameters.params['emo-vector'].key} expects "
            f"8 comma-separated floats; got {raw!r}"
        )
    try:
        values = [float(p) for p in parts]
    except ValueError as exc:
        raise InvalidArgumentError(
            f"--{RUNTIME.parameters.params['emo-vector'].key} must contain "
            f"only floats: {raw!r}"
        ) from exc
    for v in values:
        if not 0.0 <= v <= 1.0:
            raise InvalidArgumentError(
                f"--{RUNTIME.parameters.params['emo-vector'].key} components "
                f"must be in [0.0, 1.0]; got {v}"
            )
    return values
