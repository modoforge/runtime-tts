"""CosyVoice provider.

This provider follows the upstream `AutoModel` selector semantics so the
same runtime can drive current CosyVoice2 and CosyVoice3 checkpoints.
CosyVoice itself is not a PyPI package; the upstream repository
(FunAudioLLM/CosyVoice) and its `Matcha-TTS` submodule must be checked out under
``<install_root>/third_party/`` and made importable via PYTHONPATH —
the runtime CLI initializes this environment before dispatch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from modoforge_runtime_protocol.commands import MODELS_PULL

from modoforge_tts_cosyvoice_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
    UnsupportedOperationError,
)
from modoforge_tts_cosyvoice_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_cosyvoice_runtime.runtime import (
    cosyvoice_models_dir,
    cosyvoice_source_root,
    matcha_tts_root,
)


class CosyVoiceProvider(TTSRuntimeProvider):
    name = "cosyvoice"

    def __init__(self) -> None:
        self._engine: Any | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        self._engine = self._load_engine(
            model=model,
            device=device,
            load_jit=bool(load_options.get("load_jit", False)),
            load_trt=bool(load_options.get("load_trt", False)),
            load_vllm=bool(load_options.get("load_vllm", False)),
            fp16=_optional_bool(load_options.get("fp16")),
            trt_concurrent=int(load_options.get("trt_concurrent", 1) or 1),
        )

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        voice: str | None = None,
        mode: str = "auto",
        instructions: str | None = None,
        reference_audio: Path | None = None,
        reference_text: str | None = None,
        sample_rate: int | None = None,
        stream: bool = False,
        speed: float = 1.0,
        text_frontend: bool = True,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")

        engine = self._require_engine()
        extra: dict[str, Any] = dict(extra_inference_args or {})

        try:
            mode = self._resolve_mode(
                mode=mode,
                voice=voice,
                instructions=instructions,
                reference_audio=reference_audio,
                reference_text=reference_text,
            )

            common_kwargs: dict[str, Any] = {
                "stream": stream,
                "speed": speed,
                "text_frontend": text_frontend,
            }
            common_kwargs.update(extra)
            if mode == "zero-shot":
                if reference_audio is None or reference_text is None:
                    raise InvalidArgumentError(
                        "zero-shot mode requires --reference-audio and "
                        "--reference-text"
                    )
                gen = engine.inference_zero_shot(
                    text,
                    reference_text,
                    self._prompt_audio_arg(reference_audio),
                    "",
                    **common_kwargs,
                )
            elif mode == "cross-lingual":
                if reference_audio is None:
                    raise InvalidArgumentError(
                        "cross-lingual mode requires --reference-audio"
                    )
                gen = engine.inference_cross_lingual(
                    text,
                    self._prompt_audio_arg(reference_audio),
                    **common_kwargs,
                )
            elif mode == "instruct2":
                if instructions is None or reference_audio is None:
                    raise InvalidArgumentError(
                        "instruct2 mode requires --instructions and "
                        "--reference-audio"
                    )
                gen = engine.inference_instruct2(
                    text,
                    instructions,
                    self._prompt_audio_arg(reference_audio),
                    **common_kwargs,
                )
            elif mode == "instruct":
                if voice is None or instructions is None:
                    raise InvalidArgumentError(
                        "instruct mode requires --voice and --instructions "
                        "(use a CosyVoice 1 -Instruct checkpoint)"
                    )
                if not hasattr(engine, "inference_instruct"):
                    raise UnsupportedOperationError(
                        "loaded engine does not implement inference_instruct; "
                        "use a CosyVoice-300M-Instruct checkpoint"
                    )
                gen = engine.inference_instruct(
                    text,
                    voice,
                    instructions,
                    **common_kwargs,
                )
            elif mode == "sft":
                if voice is None:
                    raise InvalidArgumentError("sft mode requires --voice")
                gen = engine.inference_sft(
                    text,
                    voice,
                    **common_kwargs,
                )
            else:
                raise InvalidArgumentError(f"unsupported cosyvoice mode: {mode}")

            chunks = []
            for piece in gen:
                chunks.append(self._extract_speech(piece))
            if not chunks:
                raise ProviderExecutionError("cosyvoice produced no audio")

            wav = self._concat_speech(chunks)
        except InvalidArgumentError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"cosyvoice failed: {exc}") from exc

        sr = sample_rate or self._engine_sample_rate(engine)
        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav, output, sample_rate=sr)

    def voice_convert(
        self,
        *,
        source_audio: Path,
        reference_audio: Path,
        output: Path,
        sample_rate: int | None,
        stream: bool,
        speed: float,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        engine = self._require_engine()
        if not hasattr(engine, "inference_vc"):
            raise UnsupportedOperationError(
                "loaded engine does not implement inference_vc; "
                "use a CosyVoice 1 (300M / 300M-SFT) checkpoint"
            )
        kwargs = {"stream": stream, "speed": speed}
        kwargs.update(dict(extra_inference_args or {}))
        try:
            gen = engine.inference_vc(
                str(source_audio),
                str(reference_audio),
                **kwargs,
            )
            chunks = [self._extract_speech(piece) for piece in gen]
            if not chunks:
                raise ProviderExecutionError("cosyvoice voice-convert produced no audio")
            wav = self._concat_speech(chunks)
        except (InvalidArgumentError, UnsupportedOperationError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"cosyvoice voice_convert failed: {exc}") from exc

        sr = sample_rate or self._engine_sample_rate(engine)
        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav, output, sample_rate=sr)

    def _require_engine(self):
        if self._engine is None:
            raise ProviderExecutionError("CosyVoiceProvider.preload() was not called")
        return self._engine

    def list_speakers(self, *, model: str, device: str) -> list[str]:
        engine = self._load_engine(
            model=model,
            device=device,
            load_jit=False,
            load_trt=False,
            load_vllm=False,
            fp16=None,
            trt_concurrent=1,
        )
        if not hasattr(engine, "list_available_spks"):
            raise UnsupportedOperationError(
                "loaded engine does not implement list_available_spks"
            )
        try:
            return list(engine.list_available_spks())
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(
                f"cosyvoice list_available_spks failed: {exc}"
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        if not cosyvoice_source_root().is_dir():
            return False, (
                f"CosyVoice source not found at {cosyvoice_source_root()}; "
                "clone the upstream repo into third_party/CosyVoice"
            )
        if not matcha_tts_root().is_dir():
            return False, (
                f"Matcha-TTS source not found at {matcha_tts_root()}"
            )
        try:
            from cosyvoice.cli.cosyvoice import AutoModel  # noqa: F401
        except ImportError as exc:
            return False, f"cosyvoice not importable: {exc}"
        return True, "cosyvoice AutoModel available"

    def download_model(self, *, model: str) -> None:
        try:
            from modelscope import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "modelscope is not installed; install with extras [cosyvoice]"
            ) from exc

        target_dir = cosyvoice_models_dir() / Path(model).name
        snapshot_download(model, local_dir=str(target_dir))

    def _load_engine(
        self,
        *,
        model: str,
        device: str,
        load_jit: bool,
        load_trt: bool,
        load_vllm: bool,
        fp16: bool | None,
        trt_concurrent: int,
    ):
        try:
            from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "cosyvoice is not importable; ensure third_party/CosyVoice "
                "and third_party/Matcha-TTS are checked out and the "
                "[cosyvoice] extra is installed"
            ) from exc

        weights_dir = cosyvoice_models_dir() / Path(model).name
        if not weights_dir.is_dir():
            raise InvalidArgumentError(
                f"CosyVoice weights not found under {weights_dir}; "
                f"run `{' '.join(MODELS_PULL.argv(provider='cosyvoice', model=model))}` first"
            )

        kwargs = {
            "model_dir": str(weights_dir),
            "load_jit": load_jit,
            "load_trt": load_trt,
            "fp16": device.startswith("cuda") if fp16 is None else fp16,
            "trt_concurrent": trt_concurrent,
        }
        if self._model_kind(weights_dir) in {"cosyvoice2", "cosyvoice3"}:
            kwargs["load_vllm"] = load_vllm
        return AutoModel(**kwargs)

    @staticmethod
    def _prompt_audio_arg(reference_audio: Path) -> str:
        return str(reference_audio)

    @staticmethod
    def _resolve_mode(
        *,
        mode: str,
        voice: str | None,
        instructions: str | None,
        reference_audio: Path | None,
        reference_text: str | None,
    ) -> str:
        if mode != "auto":
            return mode
        if instructions is not None and reference_audio is not None:
            return "instruct2"
        if instructions is not None and voice is not None:
            return "instruct"
        if reference_audio is not None and reference_text is not None:
            return "zero-shot"
        if reference_audio is not None:
            return "cross-lingual"
        if voice is not None:
            return "sft"
        raise InvalidArgumentError(
            "synthesize requires --voice, --reference-audio, or "
            "--instructions + --reference-audio (or --voice)"
        )

    @staticmethod
    def _model_kind(weights_dir: Path) -> str:
        for name in ("cosyvoice3.yaml", "cosyvoice2.yaml", "cosyvoice.yaml"):
            if (weights_dir / name).is_file():
                return name.removesuffix(".yaml")
        return "cosyvoice2"

    @staticmethod
    def _extract_speech(piece) -> "object":
        if isinstance(piece, dict) and "tts_speech" in piece:
            return piece["tts_speech"]
        return piece

    @staticmethod
    def _concat_speech(chunks: list):
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError("torch is required") from exc
        return torch.cat(chunks, dim=-1)

    @staticmethod
    def _engine_sample_rate(engine) -> int:
        sr = getattr(engine, "sample_rate", None)
        if isinstance(sr, int):
            return sr
        return 24000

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


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)
