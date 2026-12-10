"""``synthesize`` subcommand for the Qwen3-TTS runtime.

Flags are registered from the runtime parameter declarations. The Qwen provider
keeps an explicit kwarg signature, so promoted generation knobs
(``--top-p``, ``--temperature``, …) are merged into the
``extra_inference_args`` mapping at call time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from modoforge_runtime_common.audit import write_request_audit
from modoforge_runtime_common.cli_helpers import (
    optional_file,
    parse_kv_pairs,
    require_absolute,
)
from modoforge_runtime_common.params import dest_of

from modoforge_tts_qwen_runtime.errors import InvalidArgumentError
from modoforge_tts_qwen_runtime.param import PROMOTED_GENERATE_KWARGS
from modoforge_tts_qwen_runtime.providers import get_tts_provider
from modoforge_tts_qwen_runtime.runtime import RUNTIME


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

    extra = parse_kv_pairs(args.extra_inference_args, label="--extra-inference-args")
    extra_inference_args: dict = {}
    for key in PROMOTED_GENERATE_KWARGS:
        attr = dest_of(key)
        value = getattr(args, attr)
        if value is None:
            continue
        if attr in extra:
            raise InvalidArgumentError(
                f"--{key} conflicts with --extra-inference-args {attr}=..."
            )
        extra_inference_args[attr] = value
    extra_inference_args.update(extra)

    provider = get_tts_provider(args.provider)
    provider.preload(
        model=args.model,
        device=args.device,
        load_options={
            "dtype": args.dtype,
            "attn_implementation": args.attn_implementation,
        },
    )
    provider_kwargs = {
        "text": text,
        "output": output,
        "voice": args.voice,
        "instructions": args.instructions,
        "language": args.language,
        "reference_audio": optional_file(args.reference_audio, "--reference-audio"),
        "reference_text": reference_text,
        "voice_file": optional_file(args.voice_file, "--voice-file"),
        "sample_rate": args.sample_rate,
        "extra_inference_args": extra_inference_args,
    }
    write_request_audit(
        runtime_name=RUNTIME.name,
        payload={
            "kind": "cli_synthesize",
            "runtime": RUNTIME.name,
            "provider": args.provider,
            "model": args.model,
            "device": args.device,
            "load_options": {
                "dtype": args.dtype,
                "attn_implementation": args.attn_implementation,
            },
            "request": {
                "provider": args.provider,
                "model": args.model,
                "device": args.device,
                "input": text,
                "output": output,
                "voice": args.voice,
                "instructions": args.instructions,
                "language": args.language,
                "reference_audio": args.reference_audio,
                "reference_text": reference_text,
                "voice_file": args.voice_file,
                "sample_rate": args.sample_rate,
                "extra_inference_args": extra_inference_args,
            },
            "items": [{
                "custom_id": None,
                "input": text,
                "output": output,
                "provider_kwargs": provider_kwargs,
            }],
        },
    )
    provider.synthesize(**provider_kwargs)
    if not output.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output}"
        )
    return 0
