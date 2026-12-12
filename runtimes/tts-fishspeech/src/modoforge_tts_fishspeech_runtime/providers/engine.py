"""Fish Speech 3.0 provider — coexisting S2-Pro and Drama 3 zero-shot TTS.

This module wraps the upstream ``fish-speech`` 3.0 inference stack following
the exact loading / serving pattern used by ``tools/server/model_manager.py``:

1. Detect model family from ``config.json`` via ``is_fish_omni_checkpoint``
   (``"drama3"`` for ``fishaudio/drama-3``, ``"s2"`` for ``fishaudio/s2-pro``).
2. Resolve the shared DAC codec path via ``resolve_codec_path`` (falling back
   to sibling ``s2-pro/codec.pth`` when a Drama 3 directory omits it).
3. ``launch_thread_safe_queue`` – background worker owning the text-to-semantic
   model (multi-GPU-capable for Drama 3, single-device for S2-Pro).
4. ``load_codec_model`` (Drama 3) or ``load_decoder_model`` (S2-Pro) – DAC
   codec used to decode VQ tokens back to waveform.
5. ``TTSInferenceEngine(llama_queue, decoder_model, precision, compile,
   model_family=...)`` – facade consuming ``ServeTTSRequest`` and yielding
   ``InferenceResult`` chunks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_protocol.commands import MODELS_PULL

from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_fishspeech_runtime.runtime import fishspeech_model_dir

_STARTUP_ONLY_KEYS = (
    "precision",
    "fp16",
    "compile",
    "decoder_config_name",
    "reference_sampling",
)


class FishSpeechProvider:
    name = "fishspeech"

    def __init__(self) -> None:
        self._engine_bundle: tuple[Any, int, str, str | None] | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: dict[str, Any],
    ) -> None:
        precision_kind = str(load_options.get("precision") or "").lower() or (
            "half" if bool(load_options.get("fp16", False)) else "bfloat16"
        )
        reference_sampling = load_options.get("reference_sampling")
        if reference_sampling is not None:
            reference_sampling = str(reference_sampling)
        self._engine_bundle = self._load_engine(
            model=model,
            device=device,
            precision_kind=precision_kind,
            compile_flag=bool(load_options.get("compile", False)),
            decoder_config_name=str(
                load_options.get("decoder_config_name", "modded_dac_vq")
            ),
            reference_sampling=reference_sampling,
        )

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        reference_audio: Path | None,
        reference_text: str | None,
        engine_options: dict[str, Any] | None = None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")

        opts = dict(engine_options or {})

        reference_id = opts.pop("reference_id", None)
        if not reference_id and (reference_audio is None or not reference_text):
            raise InvalidArgumentError(
                "fishspeech synthesize requires either --reference-id, or both "
                "--reference-audio and --reference-text"
            )

        for key in _STARTUP_ONLY_KEYS:
            if key in opts:
                raise InvalidArgumentError(
                    f"{key!r} is a startup load option, not a synthesize option"
                )
        engine, engine_sr, model_family, reference_sampling = self._require_engine()
        self._validate_inference_options(
            opts,
            model_family=model_family,
            reference_sampling=reference_sampling,
        )

        try:
            audio = self._run_inference(
                engine=engine,
                text=text,
                reference_audio=reference_audio,
                reference_text=reference_text,
                reference_id=reference_id,
                opts=opts,
            )
        except ProviderExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"fishspeech failed: {exc}") from exc

        sr = int(engine_sr) or 44100
        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(audio, output, sample_rate=sr)

    def _require_engine(self) -> tuple[Any, int, str, str | None]:
        if self._engine_bundle is None:
            raise ProviderExecutionError("FishSpeechProvider.preload() was not called")
        return self._engine_bundle

    def health_check(self) -> tuple[bool, str]:
        try:
            import fish_speech  # type: ignore  # noqa: F401
            from fish_speech.inference_engine import TTSInferenceEngine  # type: ignore  # noqa: F401
            from fish_speech.models.dac.inference import (  # type: ignore  # noqa: F401
                load_model as load_decoder_model,
            )
            from fish_speech.models.text2semantic.fish_omni.model import (  # type: ignore  # noqa: F401
                is_fish_omni_checkpoint,
            )
            from fish_speech.models.text2semantic.inference import (  # type: ignore  # noqa: F401
                launch_thread_safe_queue,
                load_codec_model,
                resolve_codec_path,
            )
            from fish_speech.utils.schema import ServeTTSRequest  # type: ignore  # noqa: F401
        except ImportError as exc:
            return False, f"fish-speech not importable: {exc}"
        return True, "fish-speech 3.0 available"

    def download_model(self, *, model: str) -> None:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface-hub is not installed; install the tts-fishspeech runtime dependencies"
            ) from exc
        target = fishspeech_model_dir(model)
        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=model, local_dir=str(target))

    # ── internals ────────────────────────────────────────────────────

    def _load_engine(
        self,
        *,
        model: str,
        device: str,
        precision_kind: str,
        compile_flag: bool,
        decoder_config_name: str,
        reference_sampling: str | None = None,
    ) -> tuple[Any, int, str, str | None]:
        try:
            import torch  # type: ignore
            from fish_speech.inference_engine import TTSInferenceEngine  # type: ignore
            from fish_speech.models.dac.inference import (  # type: ignore
                load_model as load_decoder_model,
            )
            from fish_speech.models.text2semantic.inference import (  # type: ignore
                launch_thread_safe_queue,
            )
        except ImportError as exc:
            raise MissingDependencyError(
                "fish-speech is not importable; install the tts-fishspeech runtime dependencies"
            ) from exc

        local_dir = fishspeech_model_dir(model)
        if not local_dir.is_dir() or not any(local_dir.iterdir()):
            raise InvalidArgumentError(
                f"fish-speech weights not found under {local_dir}; "
                f"run `{' '.join(MODELS_PULL.argv(provider='fishspeech', model=model))}`"
            )

        try:
            from fish_speech.models.text2semantic.fish_omni.generate import (  # type: ignore
                resolve_drama3_devices,
                resolve_drama3_dtype,
            )
            from fish_speech.models.text2semantic.fish_omni.model import (  # type: ignore
                is_fish_omni_checkpoint,
            )
            from fish_speech.models.text2semantic.inference import (  # type: ignore
                load_codec_model,
                resolve_codec_path,
            )
        except ImportError as exc:
            raise MissingDependencyError(
                "fish-speech 3.0 modules are not importable; upgrade fish-speech"
            ) from exc

        model_family = "drama3" if is_fish_omni_checkpoint(local_dir) else "s2"
        if reference_sampling is not None and model_family != "drama3":
            raise InvalidArgumentError(
                "--reference-sampling requires a Drama 3 checkpoint"
            )

        try:
            codec_path = resolve_codec_path(local_dir)
        except FileNotFoundError as exc:
            raise InvalidArgumentError(
                f"fish-speech codec checkpoint missing: {exc}"
            ) from exc

        device_kind = self._normalize_device(device, torch=torch)
        precision = torch.half if precision_kind == "half" else torch.bfloat16

        if model_family == "drama3":
            if compile_flag:
                raise InvalidArgumentError("Drama 3 does not support --compile")
            if not self._is_cuda_device_spec(device_kind):
                raise InvalidArgumentError(
                    "Drama 3 requires NVIDIA CUDA GPU(s); CPU and MPS are not supported"
                )
            try:
                devices, tower_device = resolve_drama3_devices(device_kind)
                precision = resolve_drama3_dtype(precision, [*devices, tower_device])
            except (RuntimeError, ValueError) as exc:
                raise InvalidArgumentError(str(exc)) from exc
            llama_device = device_kind
            decoder_device = tower_device
        else:
            llama_device = device_kind
            decoder_device = device_kind

        llama_queue = launch_thread_safe_queue(
            checkpoint_path=str(local_dir),
            device=llama_device,
            precision=precision,
            compile=compile_flag,
            reference_sampling=reference_sampling,
        )
        if model_family == "drama3":
            decoder_model = load_codec_model(str(codec_path), decoder_device, precision)
        else:
            decoder_model = load_decoder_model(
                config_name=decoder_config_name,
                checkpoint_path=str(codec_path),
                device=decoder_device,
            )
        engine = TTSInferenceEngine(
            llama_queue=llama_queue,
            decoder_model=decoder_model,
            precision=precision,
            compile=compile_flag,
            model_family=model_family,
        )
        engine_sr = getattr(decoder_model, "sample_rate", None)
        if engine_sr is None and hasattr(decoder_model, "spec_transform"):
            engine_sr = decoder_model.spec_transform.sample_rate
        engine_sr = int(engine_sr) if engine_sr else 44100

        return (engine, engine_sr, model_family, reference_sampling)

    @staticmethod
    def _is_cuda_device_spec(device_spec: str) -> bool:
        parts = [part.strip() for part in device_spec.split(",") if part.strip()]
        return bool(parts) and all(
            part == "cuda" or part.startswith("cuda:") for part in parts
        )

    @staticmethod
    def _validate_inference_options(
        opts: dict[str, Any],
        *,
        model_family: str,
        reference_sampling: str | None,
    ) -> None:
        if opts.get("single_chunk") and model_family != "drama3":
            raise InvalidArgumentError("--single-chunk is supported for Drama 3 only")
        epsilon_cutoff = opts.get("epsilon_cutoff")
        if epsilon_cutoff is not None:
            if model_family != "drama3":
                raise InvalidArgumentError(
                    "--epsilon-cutoff applies to Drama 3 reference sampling only"
                )
            if epsilon_cutoff > 0 and reference_sampling is None:
                raise InvalidArgumentError(
                    "--epsilon-cutoff requires --reference-sampling"
                )
        if opts.get("top_k") == 0 and (
            model_family != "drama3" or reference_sampling is None
        ):
            raise InvalidArgumentError(
                "--top-k 0 requires a Drama 3 checkpoint with --reference-sampling"
            )

    @staticmethod
    def _normalize_device(device: str, *, torch) -> str:
        device_lower = (device or "auto").lower()
        if device_lower in {"auto", ""}:
            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device_lower

    @staticmethod
    def _run_inference(
        *,
        engine,
        text: str,
        reference_audio: Path | None,
        reference_text: str | None,
        reference_id: str | None,
        opts: dict[str, Any],
    ):
        import numpy as np  # type: ignore
        from fish_speech.utils.schema import (  # type: ignore
            ServeReferenceAudio,
            ServeTTSRequest,
        )

        references: list = []
        if reference_audio is not None and reference_text:
            audio_bytes = reference_audio.read_bytes()
            references = [
                ServeReferenceAudio(audio=audio_bytes, text=reference_text),
            ]

        request_kwargs: dict[str, Any] = {
            "text": text,
            "references": references,
            "reference_id": reference_id,
            "format": "wav",
            "streaming": False,
        }
        for key in (
            "max_new_tokens",
            "chunk_length",
            "single_chunk",
            "top_p",
            "top_k",
            "repetition_penalty",
            "temperature",
            "epsilon_cutoff",
            "seed",
            "use_memory_cache",
            "normalize",
        ):
            if key in opts and opts[key] is not None:
                request_kwargs[key] = opts[key]

        req = ServeTTSRequest(**request_kwargs)

        final_audio = None
        for result in engine.inference(req):
            if result.code == "error":
                err = result.error or RuntimeError("fish-speech reported an error")
                raise ProviderExecutionError(f"fishspeech failed: {err}")
            if result.code == "final" and isinstance(result.audio, tuple):
                _sr, audio = result.audio
                final_audio = np.asarray(audio)
                break
        if final_audio is None:
            raise ProviderExecutionError("fish-speech produced no audio")
        return final_audio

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
