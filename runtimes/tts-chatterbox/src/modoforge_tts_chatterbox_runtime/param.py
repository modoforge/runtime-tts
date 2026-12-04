"""CLI parameter and command declarations for the Chatterbox runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_chatterbox_runtime.manifest import DEFAULT_MODEL, LANGUAGE_CHOICES


T3_CHOICES = ("v2", "v3")

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="chatterbox",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="Chatterbox model id",
        example="ResembleAI/chatterbox-multilingual",
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="cuda",
        request_sources=("top.device",),
    ),
    "multilingual-t3-model": ParamSpec(
        key="multilingual-t3-model",
        description="multilingual T3 checkpoint selected at model load",
        example="v3",
        choices=T3_CHOICES,
        request_sources=("load_options.multilingual_t3_model",),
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
        description="language id for multilingual models",
        example="zh",
        choices=LANGUAGE_CHOICES,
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
        description="absolute prompt/reference audio path",
        example="/abs/ref.wav",
        path_like_file=True,
        request_sources=("modoforge.reference_audio",),
        provider_arg="reference_audio",
    ),
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute directory for materialized voice artifacts",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "exaggeration": ParamSpec(
        key="exaggeration",
        description="emotion intensity for classic and multilingual models",
        example=0.7,
        type=float,
        request_sources=("modoforge.exaggeration",),
        provider_arg="exaggeration",
    ),
    "cfg-weight": ParamSpec(
        key="cfg-weight",
        description="classifier-free-guidance weight for non-turbo models",
        example=0.3,
        type=float,
        request_sources=("modoforge.cfg_weight",),
        provider_arg="cfg_weight",
    ),
    "min-p": ParamSpec(
        key="min-p",
        description="minimum probability cutoff for non-turbo models",
        example=0.05,
        type=float,
        request_sources=("modoforge.min_p",),
        provider_arg="min_p",
    ),
    "norm-loudness": ParamSpec(
        key="norm-loudness",
        description="normalize loudness for turbo models",
        example=True,
        action="boolean_optional",
        request_sources=("modoforge.norm_loudness",),
        provider_arg="norm_loudness",
    ),
    "temperature": ParamSpec(
        key="temperature",
        description="sampling temperature",
        example=0.8,
        type=float,
        request_sources=("modoforge.temperature",),
        provider_arg="temperature",
    ),
    "repetition-penalty": ParamSpec(
        key="repetition-penalty",
        description="repetition penalty",
        example=1.2,
        type=float,
        request_sources=("modoforge.repetition_penalty",),
        provider_arg="repetition_penalty",
    ),
    "top-p": ParamSpec(
        key="top-p",
        description="nucleus sampling probability mass",
        example=0.95,
        type=float,
        request_sources=("modoforge.top_p",),
        provider_arg="top_p",
    ),
    "top-k": ParamSpec(
        key="top-k",
        description="top-k sampling cutoff for turbo models",
        example=1000,
        type=int,
        request_sources=("modoforge.top_k",),
        provider_arg="top_k",
    ),
    "seed": ParamSpec(
        key="seed",
        description="random seed",
        example=42,
        type=int,
        request_sources=("modoforge.seed",),
        provider_arg="seed",
    ),
}

COMMANDS = {
    "synthesize": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("input", True),
            CommandParameter("output", True), CommandParameter("reference-audio"),
            CommandParameter("language"), CommandParameter("sample-rate"),
            CommandParameter("exaggeration"), CommandParameter("cfg-weight"),
            CommandParameter("temperature"), CommandParameter("repetition-penalty"),
            CommandParameter("min-p"), CommandParameter("top-p"),
            CommandParameter("top-k"), CommandParameter("norm-loudness"),
            CommandParameter("seed"), CommandParameter("multilingual-t3-model"),
        ),
        defaults={"provider": "chatterbox", "model": DEFAULT_MODEL},
        providers=(("tts", "chatterbox"),),
    ),
    "clone": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("reference-audio", True),
            CommandParameter("language"), CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "chatterbox", "model": DEFAULT_MODEL},
        providers=(("tts", "chatterbox"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS", "T3_CHOICES"]
