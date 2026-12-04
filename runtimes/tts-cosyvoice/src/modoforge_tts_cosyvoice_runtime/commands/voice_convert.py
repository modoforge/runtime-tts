"""``voice-convert`` subcommand — CosyVoice voice conversion (timbre transfer)."""

from __future__ import annotations

import argparse

from modoforge_tts_cosyvoice_runtime.commands._kv import parse_kv_pairs
from modoforge_tts_cosyvoice_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_cosyvoice_runtime.errors import InvalidArgumentError
from modoforge_tts_cosyvoice_runtime.providers import get_tts_provider
from modoforge_tts_cosyvoice_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "voice-convert")


def run(args: argparse.Namespace) -> int:
    source_audio = require_file(args.source_audio, "--source-audio")
    reference_audio = require_file(args.reference_audio, "--reference-audio")
    output = require_absolute(args.output, "--output")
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
    provider.voice_convert(
        source_audio=source_audio,
        reference_audio=reference_audio,
        output=output,
        sample_rate=args.sample_rate,
        stream=args.stream,
        speed=args.speed,
        extra_inference_args=extra_inference_args,
    )
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0
