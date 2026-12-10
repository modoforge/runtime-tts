"""Fish Speech provider — high-quality multilingual zero-shot cloning.

This module wraps the upstream `fish-speech` (a.k.a. *OpenAudio S1*) inference
stack so the runtime CLI can stay decoupled from the heavy ML deps. We follow
the exact loading / serving pattern that ``tools/run_webui.py`` and
``tools/server/model_manager.py`` use upstream:

1. ``launch_thread_safe_queue`` – background worker that owns the LLaMA-style
   text-to-semantic model.
2. ``load_decoder_model`` – DAC codec (``codec.pth``) used to decode VQ tokens
   back to waveform.
3. ``TTSInferenceEngine(llama_queue, decoder_model, precision, compile)`` –
   thin facade used to consume ``ServeTTSRequest`` and emit ``InferenceResult``
   chunks.

We also accept and forward fish-speech-specific knobs (``top_p``, ``temperature``,
``chunk_length``, ``seed``, ``reference_id``, ``use_memory_cache``, ``compile``,
``fp16`` …) via the ``engine_options`` dict so the CLI can expose them as
first-class arguments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_protocol.commands import MODELS_PULL

from modoforge_tts_fishspeech_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_fishspeech_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_fishspeech_runtime.runtime import fishspeech_model_dir


class FishSpeechProvider(TTSRuntimeProvider):
    name = "fishspeech"

    def __init__(self) -> None:
        self._engine_bundle: tuple[Any, int] | None = None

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
        self._engine_bundle = self._load_engine(
            model=model,
            device=device,
            precision_kind=precision_kind,
            compile_flag=bool(load_options.get("compile", False)),
            decoder_config_name=str(
                load_options.get("decoder_config_name", "modded_dac_vq")
            ),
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

        for key in ("precision", "fp16", "compile", "decoder_config_name"):
            if key in opts:
                raise InvalidArgumentError(
                    f"{key!r} is a startup load option, not a synthesize option"
                )
        engine, engine_sr = self._require_engine()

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

    def _require_engine(self) -> tuple[Any, int]:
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
            from fish_speech.models.text2semantic.inference import (  # type: ignore  # noqa: F401
                launch_thread_safe_queue,
            )
            from fish_speech.utils.schema import ServeTTSRequest  # type: ignore  # noqa: F401
        except ImportError as exc:
            return False, f"fish-speech not importable: {exc}"
        return True, "fish-speech available"

    def download_model(self, *, model: str) -> None:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface-hub is not installed; install with extras [fishspeech]"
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
    ):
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
                "fish-speech is not importable; install with extras [fishspeech]"
            ) from exc

        local_dir = fishspeech_model_dir(model)
        if not local_dir.is_dir() or not any(local_dir.iterdir()):
            raise InvalidArgumentError(
                f"fish-speech weights not found under {local_dir}; "
                f"run `{' '.join(MODELS_PULL.argv(provider='fishspeech', model=model))}`"
            )
        codec_path = local_dir / "codec.pth"
        if not codec_path.is_file():
            raise InvalidArgumentError(
                f"fish-speech codec checkpoint missing: {codec_path}"
            )

        device_kind = self._normalize_device(device, torch=torch)
        precision = torch.half if precision_kind == "half" else torch.bfloat16

        llama_queue = launch_thread_safe_queue(
            checkpoint_path=str(local_dir),
            device=device_kind,
            precision=precision,
            compile=compile_flag,
        )
        decoder_model = load_decoder_model(
            config_name=decoder_config_name,
            checkpoint_path=str(codec_path),
            device=device_kind,
        )
        engine = TTSInferenceEngine(
            llama_queue=llama_queue,
            decoder_model=decoder_model,
            precision=precision,
            compile=compile_flag,
        )
        engine_sr = getattr(decoder_model, "sample_rate", None)
        if engine_sr is None and hasattr(decoder_model, "spec_transform"):
            engine_sr = decoder_model.spec_transform.sample_rate
        engine_sr = int(engine_sr) if engine_sr else 44100

        return (engine, engine_sr)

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

        # Pull supported ServeTTSRequest knobs out of ``opts``.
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
            "top_p",
            "repetition_penalty",
            "temperature",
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
