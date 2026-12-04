"""``synthesize`` subcommand for the GPT-SoVITS runtime."""

from __future__ import annotations

import argparse

from modoforge_tts_gpt_sovits_runtime.commands._kv import parse_kv_pairs
from modoforge_tts_gpt_sovits_runtime.commands._paths import (
    require_absolute,
    require_file,
)
from modoforge_tts_gpt_sovits_runtime.errors import InvalidArgumentError
from modoforge_tts_gpt_sovits_runtime.providers import get_tts_provider
from modoforge_tts_gpt_sovits_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize")


def run(args: argparse.Namespace) -> int:
    text = args.input
    if not text.strip():
        raise InvalidArgumentError("--input must not be empty")

    reference_text = (args.reference_text or "").strip()
    if not reference_text:
        raise InvalidArgumentError("--reference-text must not be empty")

    output = require_absolute(args.output, "--output")
    gpt_model = require_file(args.gpt_model, "--gpt-model")
    sovits_model = require_file(args.sovits_model, "--sovits-model")
    reference_audio = require_file(args.reference_audio, "--reference-audio")

    if args.batch_size <= 0:
        raise InvalidArgumentError("--batch-size must be greater than 0")
    if args.speed <= 0:
        raise InvalidArgumentError("--speed must be greater than 0")
    if args.fragment_interval < 0:
        raise InvalidArgumentError("--fragment-interval must be >= 0")
    if args.sample_steps is not None and args.sample_steps <= 0:
        raise InvalidArgumentError("--sample-steps must be greater than 0")

    extra_inference_args = parse_kv_pairs(
        args.extra_inference_args, label="extra-inference-args",
    )

    provider = get_tts_provider(args.provider)
    provider.preload(
        model="gpt-sovits",
        device=args.device,
        load_options={
            "gpt_model": str(gpt_model),
            "sovits_model": str(sovits_model),
            "fp16": args.fp16,
        },
    )
    provider.synthesize(
        text=text,
        target_language=args.target_language,
        output=output,
        reference_audio=reference_audio,
        reference_text=reference_text,
        reference_language=args.reference_language,
        sample_rate=args.sample_rate,
        text_split_method=args.text_split_method,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        batch_size=args.batch_size,
        batch_threshold=args.batch_threshold,
        split_bucket=args.split_bucket,
        speed=args.speed,
        fragment_interval=args.fragment_interval,
        seed=args.seed,
        parallel_infer=args.parallel_infer,
        sample_steps=args.sample_steps,
        extra_inference_args=extra_inference_args,
    )
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0
