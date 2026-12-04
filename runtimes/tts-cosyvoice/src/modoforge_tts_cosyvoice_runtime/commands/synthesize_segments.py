"""``synthesize-segments`` — render a native CosyVoice multi-speaker batch.

Each segment selects a native CosyVoice speaker surface (``voice`` SFT
preset or zero-shot reference prompt). The command writes one wav per
segment and a result manifest; it intentionally does not mix audio.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from modoforge_tts_cosyvoice_runtime.commands._paths import (
    optional_file,
    require_absolute,
    require_file,
    safe_segment_name,
)
from modoforge_tts_cosyvoice_runtime.errors import InvalidArgumentError
from modoforge_tts_cosyvoice_runtime.providers import get_tts_provider
from modoforge_tts_cosyvoice_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "synthesize-segments")


def run(args: argparse.Namespace) -> int:
    manifest = json.loads(
        require_file(args.input_json, "--input-json").read_text(encoding="utf-8")
    )
    output_dir = require_absolute(args.output_dir, "--output-dir")
    output_json = require_absolute(args.output_json, "--output-json")
    defaults = dict(manifest.get("defaults") or {})
    segments = manifest.get("segments")
    if not isinstance(segments, list) or not segments:
        raise InvalidArgumentError("input-json must contain a non-empty segments array")

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = get_tts_provider(args.provider)
    provider.preload(
        model=args.model,
        device=args.device,
        load_options={
            "load_jit": getattr(args, "load_jit", False),
            "load_trt": getattr(args, "load_trt", False),
            "load_vllm": getattr(args, "load_vllm", False),
            "fp16": getattr(args, "fp16", None),
            "trt_concurrent": getattr(args, "trt_concurrent", 1),
        },
    )
    results = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise InvalidArgumentError(f"segment {index} must be an object")
        data = {**defaults, **segment}
        _reject_startup_overrides(data, index)
        seg_id = str(data.get("id") or f"seg-{index:04d}")
        output = output_dir / f"{safe_segment_name(seg_id)}.wav"
        speed = _positive_float(data.get("speed", 1.0), index, "speed")
        provider.synthesize(
            text=_text(data, index),
            output=output,
            voice=data.get("voice"),
            mode=str(data.get("mode") or "auto"),
            instructions=data.get("instructions"),
            reference_audio=optional_file(data.get("reference_audio"), "reference_audio"),
            reference_text=_text_or_file(data, "reference_text", "reference_text_file"),
            sample_rate=data.get("sample_rate"),
            stream=bool(data.get("stream", False)),
            speed=speed,
            text_frontend=data.get("text_frontend"),
            extra_inference_args=dict(data.get("extra_inference_args") or {}),
        )
        results.append({
            "id": seg_id,
            "index": index,
            "output": str(output),
            "voice": data.get("voice"),
        })
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"segments": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _text(data: dict[str, Any], index: int) -> str:
    value = _text_or_file(data, "text", "text_file")
    if value is None or not value.strip():
        raise InvalidArgumentError(f"segment {index} requires non-empty text or text_file")
    return value


def _text_or_file(data: dict[str, Any], text_key: str, file_key: str) -> str | None:
    if data.get(text_key) is not None:
        return str(data[text_key])
    if data.get(file_key) is not None:
        return require_file(data[file_key], file_key).read_text(encoding="utf-8").strip()
    return None


def _positive_float(value: Any, index: int, key: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise InvalidArgumentError(f"segment {index} {key!r} must be greater than 0")
    return parsed


def _positive_int(value: Any, index: int, key: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise InvalidArgumentError(f"segment {index} {key!r} must be greater than 0")
    return parsed


def _reject_startup_overrides(data: dict[str, Any], index: int) -> None:
    forbidden = {
        "model", "device", "load_jit", "load_trt", "load_vllm", "fp16",
        "trt_concurrent",
    }
    present = sorted(key for key in forbidden if key in data)
    if present:
        raise InvalidArgumentError(
            f"segment {index} contains startup-only option(s): {present}"
        )
