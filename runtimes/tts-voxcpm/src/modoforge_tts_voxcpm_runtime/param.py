"""CLI parameter and command declarations for the VoxCPM runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_tts_voxcpm_runtime.manifest import DEFAULT_MODEL, SUPPORTED_LANGUAGES


PROMOTED_GENERATE_KWARGS = (
    "cfg-value", "inference-timesteps", "normalize", "denoise", "retry-badcase",
)

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="TTS provider name",
        example="voxcpm",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="VoxCPM model id or local path",
        example=DEFAULT_MODEL,
        request_sources=("top.model",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="cuda:0",
        request_sources=("top.device",),
    ),
    "optimize": ParamSpec(
        key="optimize",
        description="enable VoxCPM load-time optimization",
        example=True,
        default=True,
        action="boolean_optional",
        request_sources=("load_options.optimize",),
    ),
    "load-denoiser": ParamSpec(
        key="load-denoiser",
        description="load the optional denoiser during model initialization",
        example=False,
        default=False,
        action="boolean_optional",
        request_sources=("load_options.load_denoiser",),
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
    "instructions": ParamSpec(
        key="instructions",
        description="natural-language voice or style instruction",
        example="A young woman with a gentle and sweet voice",
        request_sources=("top.instructions", "modoforge.instructions"),
        provider_arg="instructions",
    ),
    "language": ParamSpec(
        key="language",
        description="upper-layer language hint; VoxCPM infers language from text",
        example="Chinese",
        choices=SUPPORTED_LANGUAGES,
        request_sources=("modoforge.language",),
        provider_arg="language",
    ),
    "sample-rate": ParamSpec(
        key="sample-rate",
        description="output sample-rate override",
        example=48000,
        type=int,
        request_sources=("modoforge.sample_rate",),
        provider_arg="sample_rate",
    ),
    "reference-audio": ParamSpec(
        key="reference-audio",
        description="absolute reference audio path for controllable cloning",
        example="/abs/ref.wav",
        path_like_file=True,
        request_sources=("modoforge.reference_audio", "modoforge.reference-audio"),
        provider_arg="reference_audio",
    ),
    "reference-text": ParamSpec(
        key="reference-text",
        description="reference transcript used as prompt text when needed",
        example="reference text",
        request_sources=("modoforge.reference_text", "modoforge.reference-text"),
        provider_arg="reference_text",
    ),
    "prompt-audio": ParamSpec(
        key="prompt-audio",
        description="absolute continuation or high-fidelity prompt audio path",
        example="/abs/prompt.wav",
        path_like_file=True,
        request_sources=("modoforge.prompt_audio", "modoforge.prompt-audio"),
        provider_arg="prompt_audio",
    ),
    "prompt-text": ParamSpec(
        key="prompt-text",
        description="exact transcript of the prompt audio",
        example="prompt transcript",
        request_sources=("modoforge.prompt_text", "modoforge.prompt-text"),
        provider_arg="prompt_text",
    ),
    "artifact-dir": ParamSpec(
        key="artifact-dir",
        description="absolute directory for materialized voice artifacts",
        example="/abs/artifacts",
        path_like_dir=True,
    ),
    "cfg-value": ParamSpec(
        key="cfg-value",
        description="guidance scale, typically between 1.0 and 3.0",
        example=2.0,
        default=2.0,
        type=float,
        request_sources=("modoforge.cfg_value",),
        provider_arg="cfg_value",
    ),
    "inference-timesteps": ParamSpec(
        key="inference-timesteps",
        description="diffusion step count, typically between 4 and 30",
        example=10,
        default=10,
        type=int,
        request_sources=("modoforge.inference_timesteps",),
        provider_arg="inference_timesteps",
    ),
    "normalize": ParamSpec(
        key="normalize",
        description="enable text normalization",
        example=True,
        default=False,
        action="boolean_optional",
        request_sources=("modoforge.normalize",),
        provider_arg="normalize",
    ),
    "denoise": ParamSpec(
        key="denoise",
        description="denoise prompt or reference audio before generation",
        example=True,
        default=False,
        action="boolean_optional",
        request_sources=("modoforge.denoise",),
        provider_arg="denoise",
    ),
    "retry-badcase": ParamSpec(
        key="retry-badcase",
        description="retry abnormally short or long generations",
        example=True,
        default=True,
        action="boolean_optional",
        request_sources=("modoforge.retry_badcase",),
        provider_arg="retry_badcase",
    ),
    "extra-inference-args": ParamSpec(
        key="extra-inference-args",
        description="repeatable JSON-typed KEY=VALUE generation passthrough",
        example="temperature=0.7",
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
            CommandParameter("output", True), CommandParameter("instructions"),
            CommandParameter("language"), CommandParameter("reference-audio"),
            CommandParameter("reference-text"), CommandParameter("prompt-audio"),
            CommandParameter("prompt-text"), CommandParameter("sample-rate"),
            CommandParameter("cfg-value"), CommandParameter("inference-timesteps"),
            CommandParameter("normalize"), CommandParameter("denoise"),
            CommandParameter("retry-badcase"), CommandParameter("optimize"),
            CommandParameter("load-denoiser"),
            CommandParameter("extra-inference-args"),
        ),
        defaults={
            "provider": "voxcpm",
            "model": DEFAULT_MODEL,
            "cfg-value": None,
            "inference-timesteps": None,
            "normalize": None,
            "denoise": None,
            "retry-badcase": None,
        },
        providers=(("tts", "voxcpm"),),
    ),
    "clone": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model"),
            CommandParameter("device"), CommandParameter("reference-audio", True),
            CommandParameter("reference-text"), CommandParameter("language"),
            CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "voxcpm", "model": DEFAULT_MODEL, "language": None},
        providers=(("tts", "voxcpm"),),
    ),
    "design": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model"),
            CommandParameter("device"), CommandParameter("instructions", True),
            CommandParameter("language"), CommandParameter("artifact-dir", True),
        ),
        defaults={"provider": "voxcpm", "model": DEFAULT_MODEL, "language": None},
        providers=(("tts", "voxcpm"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS", "PROMOTED_GENERATE_KWARGS"]
