"""``synthesize-segments`` — render a Fish Speech multi-speaker segment batch.

Each segment in the input manifest must supply either ``reference_id`` or a
``reference_audio`` + ``reference_text`` pair (Fish Speech's native voice
cloning modes). One wav is written per segment plus a result manifest;
this command does not mix audio.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from modoforge_runtime_common.cli_helpers import (
    optional_file,
    require_absolute,
    require_file,
    safe_segment_name,
)

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_tts_fishspeech_runtime.providers import get_tts_provider
from modoforge_tts_fishspeech_runtime.runtime import RUNTIME

# Engine option keys legal for per-segment overrides — mirror the registry.
_ENGINE_KEYS = {
    spec.engine_options_key
    for spec in RUNTIME.parameters.provider_param_specs("synthesize").values()
    if spec.engine_options_key is not None
}
_LOAD_OPTION_KEYS = {"compile", "fp16", "decoder_config_name", "reference_sampling"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize-segments")


def run(args: argparse.Namespace) -> int:
    input_json = require_file(args.input_json, "--input-json")
    output_dir = require_absolute(args.output_dir, "--output-dir")
    output_json = require_absolute(args.output_json, "--output-json")
    manifest = json.loads(input_json.read_text(encoding="utf-8"))
    defaults = dict(manifest.get("defaults") or {})
    segments = manifest.get("segments")
    if not isinstance(segments, list) or not segments:
        raise InvalidArgumentError("input-json must contain a non-empty segments array")

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = get_tts_provider(args.provider)
    provider.preload(model=args.model, device=args.device, load_options={})
    results = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise InvalidArgumentError(f"segment {index} must be an object")
        merged = {**defaults, **segment}
        _reject_startup_overrides(merged, index)
        text = _segment_text(merged, index)
        seg_id = str(merged.get("id") or f"seg-{index:04d}")
        output = output_dir / f"{safe_segment_name(seg_id)}.wav"
        engine_options = _engine_options(merged)
        reference_audio = optional_file(merged.get("reference_audio"), "reference_audio")
        reference_text = _reference_text(merged)
        provider.synthesize(
            text=text,
            output=output,
            reference_audio=reference_audio,
            reference_text=reference_text,
            engine_options=engine_options,
        )
        results.append({
            "id": seg_id,
            "index": index,
            "output": str(output),
            "reference_id": engine_options.get("reference_id"),
        })
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps({"segments": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0


def _engine_options(data: dict[str, Any]) -> dict[str, Any]:
    opts = dict(data.get("engine_options") or {})
    for key in _ENGINE_KEYS:
        if key in _LOAD_OPTION_KEYS:
            continue
        if key in data and data[key] is not None:
            opts[key] = data[key]
    return opts


def _reject_startup_overrides(data: dict[str, Any], index: int) -> None:
    forbidden = {"model", "device", *_LOAD_OPTION_KEYS}
    present = sorted(key for key in forbidden if key in data)
    if present:
        raise InvalidArgumentError(
            f"segment {index} contains startup-only option(s): {present}"
        )


def _segment_text(data: dict[str, Any], index: int) -> str:
    if data.get("text") is not None:
        text = str(data["text"])
    elif data.get("text_file") is not None:
        text = require_file(data["text_file"], "text_file").read_text(encoding="utf-8")
    else:
        raise InvalidArgumentError(f"segment {index} requires text or text_file")
    if not text.strip():
        raise InvalidArgumentError(f"segment {index} text is empty")
    return text


def _reference_text(data: dict[str, Any]) -> str | None:
    if data.get("reference_text") is not None:
        return str(data["reference_text"])
    if data.get("reference_text_file") is not None:
        return require_file(data["reference_text_file"], "reference_text_file").read_text(encoding="utf-8").strip()
    return None
