"""``synthesize`` subcommand for the VoxCPM runtime.

The VoxCPM provider keeps an explicit kwarg signature, so promoted generation knobs
(``--cfg-value``, ``--inference-timesteps``, …) are passed as explicit
provider kwargs while ``--extra-inference-args`` remains a raw passthrough.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from modoforge_runtime_common.cli_helpers import (
    optional_file,
    parse_kv_pairs,
    require_absolute,
)
from modoforge_runtime_common.params import dest_of

from modoforge_tts_voxcpm_runtime.errors import InvalidArgumentError
from modoforge_tts_voxcpm_runtime.param import PROMOTED_GENERATE_KWARGS
from modoforge_tts_voxcpm_runtime.providers import get_tts_provider
from modoforge_tts_voxcpm_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize")


def run(args: argparse.Namespace) -> int:
    text = args.input
    if not text.strip():
        raise InvalidArgumentError("--input must not be empty")

    reference_text: str | None = None
    if args.reference_text is not None:
        reference_text = args.reference_text.strip() or None

    output: Path = require_absolute(args.output, "--output")
    output.parent.mkdir(parents=True, exist_ok=True)

    extra_inference_args = parse_kv_pairs(args.extra_inference_args, label="--extra-inference-args")
    for key in PROMOTED_GENERATE_KWARGS:
        attr = dest_of(key)
        if getattr(args, attr) is not None and attr in extra_inference_args:
            raise InvalidArgumentError(
                f"--{key} conflicts with --extra-inference-args {attr}=..."
            )

    provider = get_tts_provider(args.provider)
    provider.preload(
        model=args.model,
        device=args.device,
        load_options={
            "optimize": args.optimize,
            "load_denoiser": bool(args.load_denoiser or args.denoise),
        },
    )
    provider.synthesize(
        text=text,
        output=output,
        instructions=args.instructions,
        language=args.language,
        reference_audio=optional_file(args.reference_audio, "--reference-audio"),
        reference_text=reference_text,
        prompt_audio=optional_file(args.prompt_audio, "--prompt-audio"),
        prompt_text=args.prompt_text.strip() if args.prompt_text else None,
        cfg_value=args.cfg_value,
        inference_timesteps=args.inference_timesteps,
        normalize=args.normalize,
        denoise=args.denoise,
        retry_badcase=args.retry_badcase,
        sample_rate=args.sample_rate,
        extra_inference_args=extra_inference_args,
    )
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0
