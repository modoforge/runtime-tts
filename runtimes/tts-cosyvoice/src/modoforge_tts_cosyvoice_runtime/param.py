"""CLI parameter and command declarations for the CosyVoice runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_cosyvoice_runtime.manifest import DEFAULT_MODEL


MODE_CHOICES = (
    "auto", "sft", "zero-shot", "cross-lingual", "instruct", "instruct2",
)

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="cosyvoice",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="CosyVoice model identifier or local path",
        example=DEFAULT_MODEL,
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="cuda:0",
        request_sources=("top.device",),
    ),
    "load-jit": ParamSpec(
        key="load-jit",
        description="load CosyVoice JIT assets when supported by the model",
        example=True,
        default=False,
        action="store_true",
        request_sources=("load_options.load_jit",),
    ),
    "load-trt": ParamSpec(
        key="load-trt",
        description="load CosyVoice TensorRT assets when supported by the model",
        example=True,
        default=False,
        action="store_true",
        request_sources=("load_options.load_trt",),
    ),
    "load-vllm": ParamSpec(
        key="load-vllm",
        description="load CosyVoice vLLM flow when supported by the model",
        example=True,
        default=False,
        action="store_true",
        request_sources=("load_options.load_vllm",),
    ),
    "fp16": ParamSpec(
        key="fp16",
        description="override fp16 inference; default follows the device",
        example=True,
        action="boolean_optional",
        request_sources=("load_options.fp16",),
    ),
    "trt-concurrent": ParamSpec(
        key="trt-concurrent",
        description="TensorRT concurrent request count",
        example=2,
        default=1,
        type=int,
        request_sources=("load_options.trt_concurrent",),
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
    "mode": ParamSpec(
        key="mode",
        description="CosyVoice inference mode",
        example="zero-shot",
        default="auto",
        choices=MODE_CHOICES,
        request_sources=("modoforge.mode",),
        provider_arg="mode",
    ),
    "voice": ParamSpec(
        key="voice",
        description="SFT voice id used by sft and instruct modes",
        example="中文女",
        request_sources=("top.voice",),
        provider_arg="voice",
    ),
    "instructions": ParamSpec(
        key="instructions",
        description="inline instruction text for instruct modes",
        example="Calm, conversational delivery.",
        request_sources=("top.instructions",),
        provider_arg="instructions",
    ),
    "reference-audio": ParamSpec(
        key="reference-audio",
        description="absolute prompt/reference audio path",
        example="/abs/ref.wav",
        path_like_file=True,
        request_sources=("modoforge.reference_audio",),
        provider_arg="reference_audio",
    ),
    "reference-text": ParamSpec(
        key="reference-text",
        description="transcription text of the reference audio",
        example="reference text",
        request_sources=("modoforge.reference_text",),
        provider_arg="reference_text",
    ),
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute directory for materialized voice artifacts",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "speed": ParamSpec(
        key="speed",
        description="CosyVoice speaking speed multiplier",
        example=1.05,
        default=1.0,
        type=float,
        request_sources=("top.speed",),
        provider_arg="speed",
    ),
    "text-frontend": ParamSpec(
        key="text-frontend",
        description="override CosyVoice text frontend normalization",
        example=False,
        action="boolean_optional",
        request_sources=("modoforge.text_frontend",),
        provider_arg="text_frontend",
    ),
    "stream": ParamSpec(
        key="stream",
        description="enable CosyVoice streaming generation",
        example=True,
        default=False,
        action="store_true",
        request_sources=("modoforge.stream",),
        provider_arg="stream",
    ),
    "extra-inference-args": ParamSpec(
        key="extra-inference-args",
        description="repeatable KEY=VALUE forwarded to engine inference",
        example="min_token_count=8",
        default=[],
        action="append",
        request_sources=("modoforge.extra_inference_args",),
    ),
    "source-audio": ParamSpec(
        key="source-audio",
        description="absolute source audio path for voice conversion",
        example="/abs/source.wav",
        path_like_file=True,
        request_sources=("modoforge.source_audio",),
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
            CommandParameter("mode"), CommandParameter("instructions"),
            CommandParameter("reference-audio"), CommandParameter("reference-text"),
            CommandParameter("sample-rate"), CommandParameter("stream"),
            CommandParameter("speed"), CommandParameter("text-frontend"),
            CommandParameter("load-jit"), CommandParameter("load-trt"),
            CommandParameter("load-vllm"), CommandParameter("fp16"),
            CommandParameter("trt-concurrent"),
            CommandParameter("extra-inference-args"),
        ),
        defaults={"provider": "cosyvoice", "model": DEFAULT_MODEL},
        providers=(("tts", "cosyvoice"),),
    ),
    "clone": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True),
            CommandParameter("reference-audio", True),
            CommandParameter("reference-text", True),
            CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "cosyvoice", "model": DEFAULT_MODEL},
        providers=(("tts", "cosyvoice"),),
    ),
    "voice-convert": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("source-audio", True),
            CommandParameter("reference-audio", True), CommandParameter("output", True),
            CommandParameter("sample-rate"), CommandParameter("stream"),
            CommandParameter("speed"), CommandParameter("load-jit"),
            CommandParameter("load-trt"), CommandParameter("load-vllm"),
            CommandParameter("fp16"), CommandParameter("trt-concurrent"),
            CommandParameter("extra-inference-args"),
        ),
        defaults={"provider": "cosyvoice", "model": DEFAULT_MODEL},
        providers=(("tts", "cosyvoice"),),
    ),
    "synthesize-segments": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("input-json", True),
            CommandParameter("output-dir", True), CommandParameter("output-json", True),
        ),
        defaults={"provider": "cosyvoice", "model": DEFAULT_MODEL},
        providers=(("tts", "cosyvoice"),),
    ),
}


__all__ = ["COMMANDS", "MODE_CHOICES", "PARAMS"]
