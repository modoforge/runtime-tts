"""CLI parameter and command declarations for the Kokoro runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_kokoro_runtime.manifest import DEFAULT_MODEL


PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="kokoro",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="Kokoro model identifier",
        example="hexgrad/Kokoro-82M-v1.1-zh",
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="mps",
        request_sources=("top.device",),
    ),
    "vocab-config": ParamSpec(
        key="vocab-config",
        description="absolute native Kokoro config.json override",
        example="/abs/config.json",
        path_like_file=True,
        request_sources=("load_options.vocab_config",),
        engine_options_key="vocab_config",
    ),
    "espeak-lib": ParamSpec(
        key="espeak-lib",
        description="absolute libespeak-ng path override",
        example="/abs/libespeak-ng.so",
        path_like_file=True,
        request_sources=("load_options.espeak_lib",),
        engine_options_key="espeak_lib",
    ),
    "espeak-data": ParamSpec(
        key="espeak-data",
        description="absolute espeak-ng data directory override",
        example="/abs/espeak-data",
        path_like_dir=True,
        request_sources=("load_options.espeak_data",),
        engine_options_key="espeak_data",
    ),
    "voice": ParamSpec(
        key="voice",
        description="Kokoro voice preset id",
        example="af_bella",
        request_sources=("top.voice",),
        provider_arg="voice",
    ),
    "blend": ParamSpec(
        key="blend",
        description="weighted preset blend such as af_bella=0.6,am_michael=0.4",
        example="af_bella=0.6,am_michael=0.4",
        request_sources=("modoforge.blend",),
        engine_options_key="blend",
    ),
    "voice-file": ParamSpec(
        key="voice-file",
        description="absolute frozen native Kokoro voice tensor path",
        example="/abs/artifacts/voice.pt",
        path_like_file=True,
        request_sources=("modoforge.voice_file",),
        engine_options_key="voice_file",
    ),
    "language": ParamSpec(
        key="language",
        description="optional language hint; aliases are normalized by the provider",
        example="cmn",
        request_sources=("modoforge.language",),
        provider_arg="language",
    ),
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute directory for the frozen voice.pt artifact",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "input": ParamSpec(
        key="input",
        description="UTF-8 text content to synthesize",
        example="hello world",
        request_sources=("top.input",),
        provider_arg="text",
    ),
    "output": ParamSpec(
        key="output",
        description="absolute output audio path",
        example="/abs/out.wav",
        path_like_file=True,
        request_sources=("modoforge.output",),
        provider_arg="output",
    ),
    "sample-rate": ParamSpec(
        key="sample-rate",
        description="output sample-rate override",
        example=24000,
        type=int,
        request_sources=("modoforge.sample_rate",),
        provider_arg="sample_rate",
    ),
    "speed": ParamSpec(
        key="speed",
        description="speaking-rate multiplier from 0.5 to 2.0",
        example=1.2,
        type=float,
        request_sources=("top.speed",),
        provider_arg="speed",
    ),
    "is-phonemes": ParamSpec(
        key="is-phonemes",
        description="treat input as phonemes and skip the G2P step",
        example=True,
        default=False,
        action="store_true",
        request_sources=("modoforge.is_phonemes",),
        engine_options_key="is_phonemes",
    ),
    "trim-silence": ParamSpec(
        key="trim-silence",
        description="trim leading and trailing silence",
        example=False,
        default=True,
        action="boolean_optional",
        request_sources=("modoforge.trim_silence",),
        engine_options_key="trim_silence",
    ),
    "input-json": ParamSpec(
        key="input-json",
        description="absolute segment manifest path",
        example="/abs/dialogue.json",
        path_like_file=True,
    ),
    "output-dir": ParamSpec(
        key="output-dir",
        description="absolute directory for per-segment audio files",
        example="/abs/wavs",
        path_like_dir=True,
    ),
    "output-json": ParamSpec(
        key="output-json",
        description="absolute result manifest path",
        example="/abs/result.json",
        path_like_file=True,
    ),
}

COMMANDS = {
    "synthesize": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("input", True),
            CommandParameter("output", True), CommandParameter("voice"),
            CommandParameter("language"), CommandParameter("speed"),
            CommandParameter("sample-rate"), CommandParameter("blend"),
            CommandParameter("voice-file"), CommandParameter("vocab-config"),
            CommandParameter("is-phonemes"), CommandParameter("trim-silence"),
            CommandParameter("espeak-lib"), CommandParameter("espeak-data"),
        ),
        defaults={"provider": "kokoro", "model": DEFAULT_MODEL},
        providers=(("tts", "kokoro"),),
    ),
    "design": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("voice"),
            CommandParameter("blend"), CommandParameter("language"),
            CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "kokoro", "model": DEFAULT_MODEL},
        providers=(("tts", "kokoro"),),
    ),
    "synthesize-segments": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("input-json", True),
            CommandParameter("output-dir", True), CommandParameter("output-json", True),
        ),
        defaults={"provider": "kokoro", "model": DEFAULT_MODEL},
        providers=(("tts", "kokoro"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS"]
