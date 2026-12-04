"""CLI parameter and command declarations for the Fish Speech runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_fishspeech_runtime.manifest import DEFAULT_MODEL


PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="fishspeech",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="Fish Speech checkpoint repository id",
        example=DEFAULT_MODEL,
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="cuda",
        request_sources=("top.device",),
    ),
    "compile": ParamSpec(
        key="compile",
        description="enable torch.compile for the LLaMA decoder",
        example=True,
        default=False,
        action="store_true",
        request_sources=("load_options.compile",),
        engine_options_key="compile",
    ),
    "fp16": ParamSpec(
        key="fp16",
        description="use fp16 precision instead of bfloat16",
        example=True,
        action="boolean_optional",
        request_sources=("load_options.fp16",),
        engine_options_key="fp16",
    ),
    "decoder-config-name": ParamSpec(
        key="decoder-config-name",
        description="DAC codec Hydra configuration name",
        example="modded_dac_vq",
        default="modded_dac_vq",
        request_sources=("load_options.decoder_config_name",),
        engine_options_key="decoder_config_name",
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
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute directory for materialized voice artifacts",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "reference-audio": ParamSpec(
        key="reference-audio",
        description="absolute zero-shot reference audio path",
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
    "reference-id": ParamSpec(
        key="reference-id",
        description="named voice in an externally managed reference library",
        example="alice",
        request_sources=("modoforge.reference_id",),
        engine_options_key="reference_id",
    ),
    "normalize": ParamSpec(
        key="normalize",
        description="enable or disable English/Chinese text normalization",
        example=False,
        action="boolean_optional",
        request_sources=("modoforge.normalize",),
        engine_options_key="normalize",
    ),
    "use-memory-cache": ParamSpec(
        key="use-memory-cache",
        description="toggle the upstream KV-cache reuse path",
        example="on",
        choices=("on", "off"),
        request_sources=("modoforge.use_memory_cache",),
        engine_options_key="use_memory_cache",
    ),
    "max-new-tokens": ParamSpec(
        key="max-new-tokens",
        description="semantic token generation ceiling",
        example=1024,
        type=int,
        request_sources=("modoforge.max_new_tokens",),
        engine_options_key="max_new_tokens",
    ),
    "chunk-length": ParamSpec(
        key="chunk-length",
        description="iterative decoding chunk token size",
        example=200,
        type=int,
        request_sources=("modoforge.chunk_length",),
        engine_options_key="chunk_length",
    ),
    "top-p": ParamSpec(
        key="top-p",
        description="nucleus sampling cutoff",
        example=0.8,
        type=float,
        request_sources=("modoforge.top_p",),
        engine_options_key="top_p",
    ),
    "repetition-penalty": ParamSpec(
        key="repetition-penalty",
        description="repetition penalty",
        example=1.1,
        type=float,
        request_sources=("modoforge.repetition_penalty",),
        engine_options_key="repetition_penalty",
    ),
    "temperature": ParamSpec(
        key="temperature",
        description="sampling temperature",
        example=0.8,
        type=float,
        request_sources=("modoforge.temperature",),
        engine_options_key="temperature",
    ),
    "seed": ParamSpec(
        key="seed",
        description="reproducibility seed",
        example=42,
        type=int,
        request_sources=("modoforge.seed",),
        engine_options_key="seed",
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
            CommandParameter("output", True),
            CommandParameter("reference-audio"),
            CommandParameter("reference-text"), CommandParameter("reference-id"),
            CommandParameter("normalize"), CommandParameter("use-memory-cache"),
            CommandParameter("max-new-tokens"), CommandParameter("chunk-length"),
            CommandParameter("top-p"), CommandParameter("repetition-penalty"),
            CommandParameter("temperature"), CommandParameter("seed"),
            CommandParameter("compile"), CommandParameter("fp16"),
            CommandParameter("decoder-config-name"),
        ),
        defaults={"provider": "fishspeech", "model": DEFAULT_MODEL},
        providers=(("tts", "fishspeech"),),
    ),
    "synthesize-segments": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("input-json", True),
            CommandParameter("output-dir", True), CommandParameter("output-json", True),
        ),
        defaults={"provider": "fishspeech", "model": DEFAULT_MODEL},
        providers=(("tts", "fishspeech"),),
    ),
    "clone": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True),
            CommandParameter("reference-audio", True),
            CommandParameter("reference-text", True),
            CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "fishspeech", "model": DEFAULT_MODEL},
        providers=(("tts", "fishspeech"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS"]
