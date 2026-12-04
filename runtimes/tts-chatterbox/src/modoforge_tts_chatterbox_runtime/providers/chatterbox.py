"""Chatterbox provider.

Drives the upstream ``chatterbox-tts`` package. Voice cloning is
zero-shot (reference audio + transcript) and is frozen as a JSON voice
descriptor compatible with the main repo registry.

Per-model API selection follows the upstream ``chatterbox-tts`` modules:
- ``ResembleAI/chatterbox`` -> ``chatterbox.tts.ChatterboxTTS``
- ``ResembleAI/chatterbox-multilingual`` -> ``chatterbox.mtl_tts.ChatterboxMultilingualTTS``
- ``ResembleAI/chatterbox-turbo`` -> ``chatterbox.tts_turbo.ChatterboxTurboTTS``
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any, Mapping, NamedTuple

from modoforge_tts_chatterbox_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_chatterbox_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_chatterbox_runtime.runtime import chatterbox_model_dir


class _ModelSpec(NamedTuple):
    module: str
    class_name: str
    repo_id: str
    multilingual: bool = False


_MODEL_SPECS = {
    "ResembleAI/chatterbox": _ModelSpec(
        "chatterbox.tts",
        "ChatterboxTTS",
        "ResembleAI/chatterbox",
    ),
    "ResembleAI/chatterbox-multilingual": _ModelSpec(
        "chatterbox.mtl_tts",
        "ChatterboxMultilingualTTS",
        "ResembleAI/chatterbox",
        multilingual=True,
    ),
    "ResembleAI/chatterbox-turbo": _ModelSpec(
        "chatterbox.tts_turbo",
        "ChatterboxTurboTTS",
        "ResembleAI/chatterbox-turbo",
    ),
}


class ChatterboxProvider(TTSRuntimeProvider):
    name = "chatterbox"

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._spec: _ModelSpec | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        spec = self._model_spec(model)
        multilingual_t3_model = _optional_str(load_options.get("multilingual_t3_model"))
        if multilingual_t3_model is not None and not spec.multilingual:
            raise InvalidArgumentError(
                "multilingual_t3_model only applies to "
                "ResembleAI/chatterbox-multilingual"
            )
        self._engine = self._load_engine(
            model=model,
            device=device,
            multilingual_t3_model=multilingual_t3_model,
        )
        self._spec = spec

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        reference_audio: Path | None,
        language: str | None,
        sample_rate: int | None,
        exaggeration: float | None,
        cfg_weight: float | None,
        temperature: float | None,
        repetition_penalty: float | None,
        min_p: float | None,
        top_p: float | None,
        top_k: int | None,
        norm_loudness: bool | None,
        seed: int | None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")

        engine, spec = self._require_engine()

        kwargs: dict = {}
        if reference_audio is not None:
            kwargs["audio_prompt_path"] = str(reference_audio)
        if exaggeration is not None:
            kwargs["exaggeration"] = float(exaggeration)
        if cfg_weight is not None:
            kwargs["cfg_weight"] = float(cfg_weight)
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if repetition_penalty is not None:
            kwargs["repetition_penalty"] = float(repetition_penalty)
        if min_p is not None:
            kwargs["min_p"] = float(min_p)
        if top_p is not None:
            kwargs["top_p"] = float(top_p)
        if top_k is not None:
            kwargs["top_k"] = int(top_k)
        if norm_loudness is not None:
            kwargs["norm_loudness"] = bool(norm_loudness)
        if seed is not None:
            self._seed_torch(int(seed))
        if spec.multilingual:
            kwargs["language_id"] = language or "en"

        try:
            wav = engine.generate(text, **self._filter_generate_kwargs(engine, kwargs))
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"chatterbox failed: {exc}") from exc

        sr = sample_rate or int(getattr(engine, "sr", 0) or 24000)
        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav, output, sample_rate=sr)

    def _require_engine(self) -> tuple[Any, _ModelSpec]:
        if self._engine is None or self._spec is None:
            raise ProviderExecutionError("ChatterboxProvider.preload() was not called")
        return self._engine, self._spec

    def health_check(self) -> tuple[bool, str]:
        try:
            for spec in _MODEL_SPECS.values():
                importlib.import_module(spec.module)
        except ImportError as exc:
            return False, f"chatterbox-tts not importable: {exc}"
        return True, "chatterbox available"

    def download_model(self, *, model: str, device: str) -> None:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface-hub is not installed; install with extras [chatterbox]"
            ) from exc
        spec = self._model_spec(model)
        target = chatterbox_model_dir(model)
        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=spec.repo_id, local_dir=str(target))
        del device

    def _load_engine(
        self,
        *,
        model: str,
        device: str,
        multilingual_t3_model: str | None = None,
    ):
        spec = self._model_spec(model)
        try:
            module = importlib.import_module(spec.module)
        except ImportError as exc:
            raise MissingDependencyError(
                "chatterbox-tts is not importable; install with extras [chatterbox]"
            ) from exc
        cls = getattr(module, spec.class_name)
        loader_kwargs: dict = {}
        if spec.multilingual and multilingual_t3_model is not None:
            loader_kwargs["t3_model"] = multilingual_t3_model
        local_dir = chatterbox_model_dir(model)
        if local_dir.is_dir() and any(local_dir.iterdir()):
            return cls.from_local(str(local_dir), device=device, **loader_kwargs)
        return cls.from_pretrained(device=device, **loader_kwargs)

    @staticmethod
    def _model_spec(model: str) -> _ModelSpec:
        spec = _MODEL_SPECS.get(model)
        if spec is None:
            raise InvalidArgumentError(
                f"chatterbox does not know how to load {model!r}; "
                f"supported: {sorted(_MODEL_SPECS)}"
            )
        return spec

    @staticmethod
    def _seed_torch(seed: int) -> None:
        try:
            import torch  # type: ignore
        except ImportError:
            return
        torch.manual_seed(seed)
        cuda = getattr(torch, "cuda", None)
        manual_seed_all = getattr(cuda, "manual_seed_all", None)
        if callable(manual_seed_all):
            manual_seed_all(seed)

    @staticmethod
    def _filter_generate_kwargs(engine, kwargs: dict) -> dict:
        signature = inspect.signature(engine.generate)
        parameters = signature.parameters
        if any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            return kwargs
        return {key: value for key, value in kwargs.items() if key in parameters}

    @staticmethod
    def _write_wav(wav, output_path: Path, *, sample_rate: int) -> None:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        try:
            import torch  # type: ignore
            if isinstance(wav, torch.Tensor):
                wav = wav.detach().cpu().numpy()
        except ImportError:
            pass
        wav = np.asarray(wav)
        if wav.ndim > 1 and wav.shape[0] in (1, 2):
            wav = wav.T
        sf.write(output_path, wav, sample_rate)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)
