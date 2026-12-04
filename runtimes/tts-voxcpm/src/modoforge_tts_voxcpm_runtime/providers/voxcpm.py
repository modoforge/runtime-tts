"""Local VoxCPM provider implementation for the isolated runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from modoforge_tts_voxcpm_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_voxcpm_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_voxcpm_runtime.runtime import voxcpm_model_dir


class VoxCPMProvider(TTSRuntimeProvider):
    name = "voxcpm"

    def __init__(self) -> None:
        self._engine: Any | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        self._engine = self._load_model(
            model=model,
            device=device,
            load_denoiser=bool(load_options.get("load_denoiser", False)),
            optimize=True
            if load_options.get("optimize") is None
            else bool(load_options.get("optimize")),
        )

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        instructions: str | None,
        language: str | None,
        reference_audio: Path | None,
        reference_text: str | None,
        prompt_audio: Path | None,
        prompt_text: str | None,
        cfg_value: float | None,
        inference_timesteps: int | None,
        normalize: bool | None,
        denoise: bool | None,
        retry_badcase: bool | None,
        sample_rate: int | None,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        if prompt_audio is not None and not prompt_text:
            raise InvalidArgumentError("--prompt-audio requires --prompt-text")
        if prompt_text and prompt_audio is None and reference_audio is not None:
            prompt_audio = reference_audio
        if reference_text and not prompt_text:
            prompt_text = reference_text
            if prompt_audio is None and reference_audio is not None:
                prompt_audio = reference_audio

        engine = self._require_model()

        generate_kwargs: dict[str, Any] = dict(extra_inference_args or {})
        generate_kwargs.setdefault("cfg_value", 2.0 if cfg_value is None else cfg_value)
        generate_kwargs.setdefault(
            "inference_timesteps",
            10 if inference_timesteps is None else inference_timesteps,
        )
        if normalize is not None:
            generate_kwargs.setdefault("normalize", normalize)
        if denoise is not None:
            generate_kwargs.setdefault("denoise", denoise)
        if retry_badcase is not None:
            generate_kwargs.setdefault("retry_badcase", retry_badcase)
        if reference_audio is not None:
            generate_kwargs.setdefault("reference_wav_path", str(reference_audio))
        if prompt_audio is not None:
            generate_kwargs.setdefault("prompt_wav_path", str(prompt_audio))
            generate_kwargs.setdefault("prompt_text", prompt_text)

        try:
            wav = engine.generate(text=_compose_text(text, instructions), **generate_kwargs)
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"VoxCPM synthesis failed: {exc}") from exc

        sample_rate_out = int(sample_rate or _model_sample_rate(engine) or 48000)
        _write_audio(output, wav, sample_rate_out)

    def _require_model(self):
        if self._engine is None:
            raise ProviderExecutionError("VoxCPMProvider.preload() was not called")
        return self._engine

    def health_check(self) -> tuple[bool, str]:
        try:
            import soundfile as _soundfile  # noqa: F401
            import torch as _torch  # noqa: F401
            import voxcpm as _voxcpm  # noqa: F401
        except ImportError as exc:
            return False, f"missing dependency: {exc.name}"
        return True, "voxcpm/torch/soundfile available"

    def download_model(self, *, model: str) -> None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise MissingDependencyError("huggingface_hub is not installed") from exc
        snapshot_download(
            repo_id=model,
            local_dir=voxcpm_model_dir(model),
            local_dir_use_symlinks=False,
        )

    def inspect_model(
        self,
        *,
        model: str,
        device: str,
        dtype: str | None = None,
        attn_implementation: str | None = None,
    ) -> dict[str, Any]:
        model_path = _existing_model_path(model)
        return {
            "kind": _model_kind(model),
            "model_path": str(model_path or voxcpm_model_dir(model)),
            "speakers": [],
        }

    def _load_model(
        self,
        *,
        model: str,
        device: str,
        load_denoiser: bool,
        optimize: bool,
    ):
        local_model = voxcpm_model_dir(model)
        model_path = str(local_model if local_model.is_dir() else model)
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise MissingDependencyError(
                "VoxCPM runtime requires voxcpm, torch and soundfile"
            ) from exc

        try:
            loaded = VoxCPM.from_pretrained(
                model_path,
                device=device or "auto",
                load_denoiser=load_denoiser,
                optimize=optimize,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(
                f"failed to load VoxCPM model {model_path!r}: {exc}"
            ) from exc
        return loaded


def _compose_text(text: str, instructions: str | None) -> str:
    prompt = (instructions or "").strip()
    if not prompt:
        return text
    stripped = text.lstrip()
    if stripped.startswith("(") or stripped.startswith("（"):
        return text
    return f"({prompt}){text}"


def _model_kind(model: str) -> str:
    lower = model.lower()
    if "voxcpm2" in lower:
        return "voxcpm2"
    if "voxcpm1.5" in lower or "voxcpm-0.5b" in lower:
        return "legacy"
    return "unknown"


def _existing_model_path(model: str) -> Path | None:
    explicit = Path(model).expanduser()
    if explicit.is_dir():
        return explicit.resolve()
    cached = voxcpm_model_dir(model)
    if cached.is_dir():
        return cached.resolve()
    return None


def _model_sample_rate(engine: Any) -> int | None:
    tts_model = getattr(engine, "tts_model", None)
    value = getattr(tts_model, "sample_rate", None)
    if value is None:
        return None
    return int(value)


def _write_audio(path: Path, wav: Any, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf = _require_soundfile()
    sf.write(str(path), wav, sample_rate)


def _require_soundfile():
    try:
        import soundfile as sf
    except ImportError as exc:
        raise MissingDependencyError("soundfile is not installed") from exc
    return sf
