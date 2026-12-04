"""``synthesize-segments`` — render a native Kokoro multi-voice batch."""

from __future__ import annotations

import argparse
import json
from typing import Any

from modoforge_tts_kokoro_runtime.commands._paths import (
    require_absolute,
    require_file,
    safe_segment_name,
)
from modoforge_tts_kokoro_runtime.errors import InvalidArgumentError
from modoforge_tts_kokoro_runtime.providers import get_tts_provider
from modoforge_tts_kokoro_runtime.providers.kokoro import _ENGINE_OPTION_KEYS
from modoforge_tts_kokoro_runtime.runtime import RUNTIME


_LOAD_OPTION_KEYS = {"vocab_config", "espeak_lib", "espeak_data"}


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
    provider.preload(model=args.model, device=args.device, load_options={})
    results = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise InvalidArgumentError(f"segment {index} must be an object")
        data = {**defaults, **segment}
        _reject_startup_overrides(data, index)
        seg_id = str(data.get("id") or f"seg-{index:04d}")
        output = output_dir / f"{safe_segment_name(seg_id)}.wav"
        engine_options = _engine_options(data)
        provider.synthesize(
            text=_text(data, index),
            output=output,
            voice=data.get("voice"),
            language=data.get("language"),
            sample_rate=data.get("sample_rate"),
            speed=data.get("speed"),
            engine_options=engine_options,
        )
        results.append({
            "id": seg_id,
            "index": index,
            "output": str(output),
            "voice": data.get("voice"),
            "blend": engine_options.get("blend"),
            "voice_file": engine_options.get("voice_file"),
        })
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"segments": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _engine_options(data: dict[str, Any]) -> dict[str, Any]:
    opts = dict(data.get("engine_options") or {})
    for key in _ENGINE_OPTION_KEYS:
        if key in _LOAD_OPTION_KEYS:
            continue
        if key in data and data[key] is not None:
            opts[key] = data[key]
    return {k: v for k, v in opts.items() if k in _ENGINE_OPTION_KEYS}


def _reject_startup_overrides(data: dict[str, Any], index: int) -> None:
    forbidden = {"model", "device", *_LOAD_OPTION_KEYS}
    present = sorted(key for key in forbidden if key in data)
    if present:
        raise InvalidArgumentError(
            f"segment {index} contains startup-only option(s): {present}"
        )


def _text(data: dict[str, Any], index: int) -> str:
    if data.get("text") is not None:
        text = str(data["text"])
    elif data.get("text_file") is not None:
        text = require_file(data["text_file"], "text_file").read_text(encoding="utf-8")
    else:
        raise InvalidArgumentError(f"segment {index} requires text or text_file")
    if not text.strip():
        raise InvalidArgumentError(f"segment {index} text is empty")
    return text
