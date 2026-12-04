"""CLI parameter and command declarations for the Qwen TTS runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_qwen_runtime.manifest import (
    DEFAULT_BASE_MODEL,
    DEFAULT_CUSTOM_VOICE_MODEL,
    DEFAULT_VOICE,
    DEFAULT_VOICE_DESIGN_MODEL,
    SUPPORTED_LANGUAGES,
)


DTYPE_CHOICES = ("auto", "bfloat16", "float16", "float32")
PROMOTED_GENERATE_KWARGS = (
    "max-new-tokens", "temperature", "top-p", "top-k",
    "repetition-penalty", "do-sample", "seed",
)

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="qwen",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="Qwen3-TTS model id or local path",
        example=DEFAULT_CUSTOM_VOICE_MODEL,
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, or cuda:0",
        example="cuda:0",
        request_sources=("top.device",),
    ),
    "dtype": ParamSpec(
        key="dtype",
        description="model compute dtype",
        example="bfloat16",
        choices=DTYPE_CHOICES,
        request_sources=("load_options.dtype",),
    ),
    "attn-implementation": ParamSpec(
        key="attn-implementation",
        description="attention backend",
        example="flash_attention_2",
        request_sources=("load_options.attn_implementation",),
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
    "language": ParamSpec(
        key="language",
        description="synthesis language",
        example="Chinese",
        choices=SUPPORTED_LANGUAGES,
        request_sources=("modoforge.language",),
        provider_arg="language",
    ),
    "sample-rate": ParamSpec(
        key="sample-rate",
        description="output sample-rate override",
        example=24000,
        type=int,
        request_sources=("modoforge.sample_rate",),
        provider_arg="sample_rate",
    ),
    "reference-audio": ParamSpec(
        key="reference-audio",
        description="absolute reference audio path",
        example="/abs/ref.wav",
        path_like_file=True,
        request_sources=("modoforge.reference_audio",),
        provider_arg="reference_audio",
    ),
    "reference-text": ParamSpec(
        key="reference-text",
        description="reference transcript text",
        example="reference text",
        request_sources=("modoforge.reference_text",),
        provider_arg="reference_text",
    ),
    "voice-file": ParamSpec(
        key="voice-file",
        description="absolute frozen voice prompt path",
        example="/abs/artifacts/voice.pt",
        path_like_file=True,
        request_sources=("modoforge.voice_file",),
        provider_arg="voice_file",
    ),
    "voice": ParamSpec(
        key="voice",
        description="CustomVoice speaker id",
        example=DEFAULT_VOICE,
        request_sources=("top.voice",),
        provider_arg="voice",
    ),
    "instructions": ParamSpec(
        key="instructions",
        description="voice style or design instruction",
        example="Speak warmly and slowly.",
        request_sources=("top.instructions",),
        provider_arg="instructions",
    ),
    "x-vector-only": ParamSpec(
        key="x-vector-only",
        description="create an x-vector-only prompt",
        example=True,
        default=False,
        action="store_true",
    ),
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute voice artifact directory",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "max-new-tokens": ParamSpec(
        key="max-new-tokens",
        description="safety ceiling for generated audio tokens",
        example=2048,
        type=int,
        request_sources=("modoforge.max_new_tokens",),
        engine_options_key="max_new_tokens",
    ),
    "temperature": ParamSpec(
        key="temperature",
        description="sampling temperature",
        example=0.7,
        type=float,
        request_sources=("modoforge.temperature",),
        engine_options_key="temperature",
    ),
    "top-p": ParamSpec(
        key="top-p",
        description="nucleus sampling probability mass",
        example=0.8,
        type=float,
        request_sources=("modoforge.top_p",),
        engine_options_key="top_p",
    ),
    "top-k": ParamSpec(
        key="top-k",
        description="top-k sampling cutoff",
        example=40,
        type=int,
        request_sources=("modoforge.top_k",),
        engine_options_key="top_k",
    ),
    "repetition-penalty": ParamSpec(
        key="repetition-penalty",
        description="repeated-token penalty",
        example=1.1,
        type=float,
        request_sources=("modoforge.repetition_penalty",),
        engine_options_key="repetition_penalty",
    ),
    "do-sample": ParamSpec(
        key="do-sample",
        description="enable stochastic sampling",
        example=True,
        action="boolean_optional",
        request_sources=("modoforge.do_sample",),
        engine_options_key="do_sample",
    ),
    "seed": ParamSpec(
        key="seed",
        description="random seed",
        example=42,
        type=int,
        request_sources=("modoforge.seed",),
        engine_options_key="seed",
    ),
    "extra-inference-args": ParamSpec(
        key="extra-inference-args",
        description="repeatable KEY=VALUE forwarded to generation",
        example="min_new_tokens=8",
        default=[],
        action="append",
        request_sources=("modoforge.extra_inference_args",),
    ),
}

COMMANDS = {
    "synthesize": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model"),
            CommandParameter("device"), CommandParameter("input", True),
            CommandParameter("output", True), CommandParameter("voice"),
            CommandParameter("instructions"), CommandParameter("language"),
            CommandParameter("reference-audio"), CommandParameter("reference-text"),
            CommandParameter("voice-file"), CommandParameter("dtype"),
            CommandParameter("attn-implementation"), CommandParameter("sample-rate"),
            CommandParameter("max-new-tokens"), CommandParameter("temperature"),
            CommandParameter("top-p"), CommandParameter("top-k"),
            CommandParameter("repetition-penalty"), CommandParameter("do-sample"),
            CommandParameter("seed"), CommandParameter("extra-inference-args"),
        ),
        defaults={
            "provider": "qwen",
            "model": DEFAULT_CUSTOM_VOICE_MODEL,
            "voice": DEFAULT_VOICE,
            "language": "Auto",
            "dtype": "auto",
        },
        providers=(("tts", "qwen"),),
    ),
    "clone": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model"),
            CommandParameter("device"), CommandParameter("reference-audio", True),
            CommandParameter("reference-text"), CommandParameter("x-vector-only"),
            CommandParameter("language"), CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "qwen", "model": DEFAULT_BASE_MODEL},
        providers=(("tts", "qwen"),),
    ),
    "design": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model"),
            CommandParameter("device"), CommandParameter("instructions", True),
            CommandParameter("voice"), CommandParameter("language"),
            CommandParameter("artifact-dir", True),
        ),
        defaults={
            "provider": "qwen",
            "model": DEFAULT_VOICE_DESIGN_MODEL,
            "language": "Auto",
        },
        providers=(("tts", "qwen"),),
    ),
}


__all__ = ["COMMANDS", "DTYPE_CHOICES", "PARAMS", "PROMOTED_GENERATE_KWARGS"]
