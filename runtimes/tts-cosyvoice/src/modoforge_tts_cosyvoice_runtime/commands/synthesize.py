"""``synthesize`` subcommand for the CosyVoice runtime.

CosyVoice providers consume every knob as a direct keyword argument.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from modoforge_tts_cosyvoice_runtime.commands._kv import parse_kv_pairs
from modoforge_tts_cosyvoice_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_cosyvoice_runtime.errors import InvalidArgumentError
from modoforge_tts_cosyvoice_runtime.providers import get_tts_provider
from modoforge_tts_cosyvoice_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize")


def run(args: argparse.Namespace) -> int:
    text = args.input
    if not text.strip():
        raise InvalidArgumentError("--input must not be empty")

    output = require_absolute(args.output, "--output")
    instructions: str | None = None
    if args.instructions is not None:
        instructions = args.instructions.strip()
        if not instructions:
            raise InvalidArgumentError("--instructions must not be empty")

    reference_audio: Path | None = None
    if args.reference_audio is not None:
        reference_audio = require_file(args.reference_audio, "--reference-audio")
    reference_text: str | None = None
    if args.reference_text is not None:
        reference_text = args.reference_text.strip()
        if not reference_text:
            raise InvalidArgumentError("--reference-text must not be empty")
    if args.speed <= 0:
        raise InvalidArgumentError("--speed must be greater than 0")
    if args.trt_concurrent <= 0:
        raise InvalidArgumentError("--trt-concurrent must be greater than 0")

    extra_inference_args = parse_kv_pairs(
        args.extra_inference_args, label="extra-inference-args",
    )

    provider = get_tts_provider(args.provider)
    provider.preload(
        model=args.model,
        device=args.device,
        load_options={
            "load_jit": args.load_jit,
            "load_trt": args.load_trt,
            "load_vllm": args.load_vllm,
            "fp16": args.fp16,
            "trt_concurrent": args.trt_concurrent,
        },
    )
    provider.synthesize(
        text=text,
        output=output,
        voice=args.voice,
        mode=args.mode,
        instructions=instructions,
        reference_audio=reference_audio,
        reference_text=reference_text,
        sample_rate=args.sample_rate,
        stream=args.stream,
        speed=args.speed,
        text_frontend=args.text_frontend,
        extra_inference_args=extra_inference_args,
    )
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0
