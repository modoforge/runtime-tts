"""F5-TTS provider — zero-shot reference-audio cloning."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from modoforge_tts_f5_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_f5_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_f5_runtime.runtime import f5_model_dir


# Keys forwarded to f5_tts.api.F5TTS.__init__ (see upstream api.py).
_LOAD_KEYS: tuple[str, ...] = (
    "ckpt_file",
    "vocab_file",
    "ode_method",
    "use_ema",
    "vocoder_local_path",
    "hf_cache_dir",
)

# Keys forwarded to F5TTS.infer (see upstream api.py).
_INFER_KEYS: tuple[str, ...] = (
    "target_rms",
    "cross_fade_duration",
    "sway_sampling_coef",
    "cfg_strength",
    "nfe_step",
    "fix_duration",
    "remove_silence",
    "seed",
)


class F5TTSProvider(TTSRuntimeProvider):
    name = "f5-tts"

    def __init__(self) -> None:
        self._engine: Any | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        load_kwargs = {
            key: load_options[key]
            for key in _LOAD_KEYS
            if key in load_options
        }
        self._engine = self._load_engine(
            model=model,
            device=device,
            **load_kwargs,
        )

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        reference_audio: Path | None,
        reference_text: str | None,
        sample_rate: int | None,
        speed: float | None,
        engine_options: Mapping[str, Any] | None = None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")
        if reference_audio is None or not reference_text:
            raise InvalidArgumentError(
                "f5-tts synthesize requires --reference-audio and --reference-text"
            )

        opts: dict[str, Any] = dict(engine_options or {})
        infer_kwargs = {k: opts.pop(k) for k in _INFER_KEYS if k in opts}
        if opts:
            raise InvalidArgumentError(
                f"unknown f5-tts engine options: {sorted(opts)}"
            )

        engine = self._require_engine()

        try:
            audio, engine_sr, _ = engine.infer(
                ref_file=str(reference_audio),
                ref_text=reference_text,
                gen_text=text,
                speed=float(speed) if speed is not None else 1.0,
                show_info=lambda *_a, **_k: None,
                **infer_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"f5-tts failed: {exc}") from exc

        sr = sample_rate or int(engine_sr) or 24000
        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(audio, output, sample_rate=sr)

    def _require_engine(self):
        if self._engine is None:
            raise ProviderExecutionError("F5TTSProvider.preload() was not called")
        return self._engine

    def health_check(self) -> tuple[bool, str]:
        try:
            import f5_tts  # type: ignore  # noqa: F401
        except ImportError as exc:
            return False, f"f5-tts not importable: {exc}"
        return True, "f5-tts available"

    def download_model(self, *, model: str, device: str) -> None:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface-hub is not installed; install with extras [f5]"
            ) from exc
        del device
        # F5-TTS publishes weights under SWivid/F5-TTS on HuggingFace; we
        # snapshot the relevant checkpoint subfolder by model id.
        target_dir = f5_model_dir(model)
        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="SWivid/F5-TTS",
            allow_patterns=[f"{model}/*"],
            local_dir=str(target_dir.parent),
        )

    def _load_engine(self, *, model: str, device: str, **kwargs: Any):
        try:
            from f5_tts.api import F5TTS  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "f5-tts is not importable; install with extras [f5]"
            ) from exc
        # Drop None values so we keep upstream defaults.
        clean = {k: v for k, v in kwargs.items() if v is not None}
        # Upstream F5-TTS may lazily resolve checkpoints through cached_path;
        # keep that cache under MODOFORGE_MODELS_DIR/tts_f5/_cache instead of the
        # process/user default cache root.
        hf_home = os.environ.get("HF_HOME")
        if hf_home and "hf_cache_dir" not in clean:
            clean["hf_cache_dir"] = hf_home
        return F5TTS(model=model, device=device, **clean)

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
