"""CLI parameter and command declarations for the F5-TTS runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_f5_runtime.manifest import DEFAULT_MODEL


PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="f5-tts",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="F5-TTS model identifier",
        example=DEFAULT_MODEL,
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="cuda",
        request_sources=("top.device",),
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
        description="speaking speed multiplier",
        example=1.05,
        type=float,
        request_sources=("top.speed",),
        provider_arg="speed",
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
        example="the quick brown fox",
        request_sources=("modoforge.reference_text",),
        provider_arg="reference_text",
    ),
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute directory for materialized voice artifacts",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "ckpt-file": ParamSpec(
        key="ckpt-file",
        description="absolute checkpoint path overriding the default checkpoint",
        example="/abs/model.safetensors",
        path_like_file=True,
        request_sources=("modoforge.ckpt_file", "load_options.ckpt_file"),
        engine_options_key="ckpt_file",
    ),
    "vocab-file": ParamSpec(
        key="vocab-file",
        description="absolute custom vocab.txt path",
        example="/abs/vocab.txt",
        path_like_file=True,
        request_sources=("modoforge.vocab_file", "load_options.vocab_file"),
        engine_options_key="vocab_file",
    ),
    "ode-method": ParamSpec(
        key="ode-method",
        description="ODE solver",
        example="euler",
        default="euler",
        request_sources=("modoforge.ode_method", "load_options.ode_method"),
        engine_options_key="ode_method",
    ),
    "use-ema": ParamSpec(
        key="use-ema",
        description="enable or disable EMA weights",
        example=False,
        action="boolean_optional",
        request_sources=("modoforge.use_ema", "load_options.use_ema"),
        engine_options_key="use_ema",
    ),
    "vocoder-local-path": ParamSpec(
        key="vocoder-local-path",
        description="absolute local vocoder snapshot path",
        example="/abs/vocos",
        path_like_file=True,
        request_sources=("modoforge.vocoder_local_path", "load_options.vocoder_local_path"),
        engine_options_key="vocoder_local_path",
    ),
    "hf-cache-dir": ParamSpec(
        key="hf-cache-dir",
        description="Hugging Face cache directory used by cached_path",
        example="/abs/hf-cache",
        path_like_dir=True,
        request_sources=("modoforge.hf_cache_dir", "load_options.hf_cache_dir"),
        engine_options_key="hf_cache_dir",
    ),
    "target-rms": ParamSpec(
        key="target-rms",
        description="target RMS loudness",
        example=0.1,
        type=float,
        request_sources=("modoforge.target_rms",),
        engine_options_key="target_rms",
    ),
    "nfe-step": ParamSpec(
        key="nfe-step",
        description="denoising step count controlling quality and latency",
        example=48,
        type=int,
        request_sources=("modoforge.nfe_step",),
        engine_options_key="nfe_step",
    ),
    "cfg-strength": ParamSpec(
        key="cfg-strength",
        description="classifier-free guidance strength",
        example=2.2,
        type=float,
        request_sources=("modoforge.cfg_strength",),
        engine_options_key="cfg_strength",
    ),
    "sway-sampling-coef": ParamSpec(
        key="sway-sampling-coef",
        description="sway sampling coefficient",
        example=-1.0,
        default=-1.0,
        type=float,
        request_sources=("modoforge.sway_sampling_coef",),
        engine_options_key="sway_sampling_coef",
    ),
    "fix-duration": ParamSpec(
        key="fix-duration",
        description="forced generated audio duration in seconds",
        example=3.5,
        type=float,
        request_sources=("modoforge.fix_duration",),
        engine_options_key="fix_duration",
    ),
    "seed": ParamSpec(
        key="seed",
        description="random generation seed",
        example=42,
        type=int,
        request_sources=("modoforge.seed",),
        engine_options_key="seed",
    ),
    "cross-fade-duration": ParamSpec(
        key="cross-fade-duration",
        description="cross-fade duration between long-text chunks",
        example=0.2,
        type=float,
        request_sources=("modoforge.cross_fade_duration",),
        engine_options_key="cross_fade_duration",
    ),
    "remove-silence": ParamSpec(
        key="remove-silence",
        description="remove leading and trailing silence",
        example=True,
        action="boolean_optional",
        request_sources=("modoforge.remove_silence",),
        engine_options_key="remove_silence",
    ),
}

COMMANDS = {
    "synthesize": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True), CommandParameter("input", True),
            CommandParameter("output", True), CommandParameter("reference-audio"),
            CommandParameter("reference-text"), CommandParameter("sample-rate"),
            CommandParameter("speed"), CommandParameter("ckpt-file"),
            CommandParameter("vocab-file"), CommandParameter("ode-method"),
            CommandParameter("use-ema"), CommandParameter("vocoder-local-path"),
            CommandParameter("hf-cache-dir"), CommandParameter("target-rms"),
            CommandParameter("nfe-step"), CommandParameter("cfg-strength"),
            CommandParameter("sway-sampling-coef"), CommandParameter("fix-duration"),
            CommandParameter("seed"), CommandParameter("cross-fade-duration"),
            CommandParameter("remove-silence"),
        ),
        defaults={"provider": "f5-tts", "model": DEFAULT_MODEL},
        providers=(("tts", "f5-tts"),),
    ),
    "clone": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device", True),
            CommandParameter("reference-audio", True),
            CommandParameter("reference-text", True),
            CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "f5-tts", "model": DEFAULT_MODEL},
        providers=(("tts", "f5-tts"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS"]
