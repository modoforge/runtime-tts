"""Local Qwen3-TTS provider implementation for the isolated runtime."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import util as importlib_util
from pathlib import Path
from typing import Any, Mapping

from modoforge_runtime_protocol.commands import MODELS_PULL

from modoforge_tts_qwen_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_qwen_runtime.manifest import CUSTOM_VOICE_SPEAKERS
from modoforge_tts_qwen_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_qwen_runtime.runtime import qwen_model_dir


class QwenProvider(TTSRuntimeProvider):
    name = "qwen"

    def __init__(self) -> None:
        self._loaded_model: Any | None = None
        self._loaded_model_key: tuple[str, str, str | None, str | None] | None = None
        self._loaded_model_name: str | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        self._load_model(
            model=model,
            device=device,
            dtype=_optional_str(load_options.get("dtype")),
            attn_implementation=_optional_str(
                load_options.get("attn_implementation")
            ),
        )

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        voice: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        reference_audio: Path | None = None,
        reference_text: str | None = None,
        voice_file: Path | None = None,
        sample_rate: int | None = None,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        engine_options = dict(extra_inference_args or {})
        if voice_file is not None and reference_audio is not None:
            raise InvalidArgumentError(
                "--voice-file and --reference-audio are mutually exclusive"
            )

        tts = self._require_model()
        kind = _model_kind(self._loaded_model_name or "", tts)

        try:
            if voice_file is not None:
                prompt_items = _load_prompt_items(voice_file)
                wavs, sr = tts.generate_voice_clone(
                    text=text,
                    language=language or "Auto",
                    voice_clone_prompt=prompt_items,
                    **engine_options,
                )
            elif kind == "custom_voice":
                if not voice:
                    raise InvalidArgumentError(
                        "--voice is required for Qwen3-TTS CustomVoice models"
                    )
                wavs, sr = tts.generate_custom_voice(
                    text=text,
                    language=language or "Auto",
                    speaker=voice,
                    instruct=instructions or "",
                    **engine_options,
                )
            elif kind == "voice_design":
                if not instructions:
                    raise InvalidArgumentError(
                        "--instructions is required for Qwen3-TTS VoiceDesign models"
                    )
                wavs, sr = tts.generate_voice_design(
                    text=text,
                    language=language or "Auto",
                    instruct=instructions,
                    **engine_options,
                )
            else:
                if reference_audio is None:
                    raise InvalidArgumentError(
                        "Qwen3-TTS Base models require --reference-audio or "
                        "--voice-file"
                    )
                wavs, sr = tts.generate_voice_clone(
                    text=text,
                    language=language or "Auto",
                    ref_audio=str(reference_audio),
                    ref_text=reference_text,
                    **engine_options,
                )
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"Qwen3-TTS synthesis failed: {exc}") from exc

        _write_audio(output, wavs[0], int(sample_rate or sr))

    def synthesize_batch(self, *, items: list[Mapping[str, Any]]) -> None:
        if not items:
            return

        native_groups: dict[str, list[Mapping[str, Any]]] = {}
        scalar_items: list[Mapping[str, Any]] = []
        for item in items:
            key = _native_custom_voice_batch_key(item)
            if key is None:
                scalar_items.append(item)
            else:
                native_groups.setdefault(key, []).append(item)

        for item in scalar_items:
            self.synthesize(**dict(item))

        if not native_groups:
            return

        tts = self._require_model()
        kind = _model_kind(self._loaded_model_name or "", tts)
        for group in native_groups.values():
            if kind != "custom_voice":
                for item in group:
                    self.synthesize(**dict(item))
                continue

            self._synthesize_custom_voice_batch(tts=tts, items=group)

    def _synthesize_custom_voice_batch(
        self,
        *,
        tts: Any,
        items: list[Mapping[str, Any]],
    ) -> None:
        engine_options = _shared_extra_inference_args(items)

        texts: list[str] = []
        languages: list[str] = []
        speakers: list[str] = []
        instructs: list[str] = []

        for item in items:
            voice = item.get("voice")
            if not voice:
                raise InvalidArgumentError(
                    "--voice is required for Qwen3-TTS CustomVoice models"
                )
            texts.append(str(item["text"]))
            languages.append(str(item.get("language") or "Auto"))
            speakers.append(str(voice))
            instructs.append(str(item.get("instructions") or ""))

        try:
            wavs, sr = tts.generate_custom_voice(
                text=texts,
                language=languages,
                speaker=speakers,
                instruct=instructs,
                **engine_options,
            )
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(
                f"Qwen3-TTS custom voice batch synthesis failed: {exc}"
            ) from exc

        if len(wavs) != len(items):
            raise ProviderExecutionError(
                "Qwen3-TTS custom voice batch returned "
                f"{len(wavs)} wavs for {len(items)} item(s)"
            )

        for item, wav in zip(items, wavs, strict=True):
            output = item["output"]
            sample_rate = item.get("sample_rate")
            _write_audio(Path(output), wav, int(sample_rate or sr))

    def create_voice_prompt(
        self,
        *,
        model: str,
        device: str,
        reference_audio: Path,
        reference_text: str | None,
        x_vector_only: bool,
        output: Path,
    ) -> None:
        tts = self._load_model(
            model=model,
            device=device,
            dtype=None,
            attn_implementation=None,
        )
        try:
            items = tts.create_voice_clone_prompt(
                ref_audio=str(reference_audio),
                ref_text=reference_text,
                x_vector_only_mode=x_vector_only,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(
                f"Qwen3-TTS voice clone prompt failed: {exc}"
            ) from exc

        torch = _require_torch()
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"items": [asdict(item) for item in items]}, output)

    def health_check(self) -> tuple[bool, str]:
        try:
            import qwen_tts as _qwen_tts  # noqa: F401
            import soundfile as _soundfile  # noqa: F401
            import torch as _torch  # noqa: F401
        except ImportError as exc:
            return False, f"missing dependency: {exc.name}"
        return True, "qwen-tts/torch/soundfile available"

    def download_model(self, *, model: str) -> None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise MissingDependencyError("huggingface_hub is not installed") from exc
        snapshot_download(
            repo_id=model,
            local_dir=qwen_model_dir(model),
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
        if model_path is None:
            expected = qwen_model_dir(model)
            raise InvalidArgumentError(
                f"Qwen model is not available locally: {model!r}; "
                f"expected {expected}. "
                f"Run `{' '.join(MODELS_PULL.argv(provider='qwen', model=model))}` first "
                "or pass an existing local model directory."
            )

        tts = self._load_model(
            model=str(model_path),
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
        kind = _loaded_model_kind(tts)
        speakers = _model_speakers(tts)
        if kind == "custom_voice" and not speakers:
            speakers = [item["speaker"] for item in CUSTOM_VOICE_SPEAKERS]
        return {
            "kind": kind,
            "model_path": str(model_path),
            "speakers": speakers,
        }

    def _load_model(
        self,
        *,
        model: str,
        device: str,
        dtype: str | None,
        attn_implementation: str | None,
    ):
        local_model = qwen_model_dir(model)
        model_path = str(local_model if local_model.is_dir() else model)
        effective_attn_implementation = _effective_attn_implementation(
            device=device,
            requested=attn_implementation,
        )
        cache_key = (model_path, device, dtype, effective_attn_implementation)
        if self._loaded_model is not None:
            if cache_key == self._loaded_model_key:
                return self._loaded_model
            raise InvalidArgumentError(
                "QwenProvider is already loaded with a different model or "
                "load option set; start a separate runtime server for "
                f"{model_path!r} on {device!r}"
            )

        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise MissingDependencyError(
                "Qwen3-TTS runtime requires qwen-tts, torch and soundfile"
            ) from exc

        kwargs: dict[str, Any] = {"device_map": device}
        torch_dtype = _dtype_from_string(dtype, torch, device)
        if torch_dtype is not None:
            kwargs["dtype"] = torch_dtype
        if effective_attn_implementation:
            kwargs["attn_implementation"] = effective_attn_implementation

        try:
            loaded = Qwen3TTSModel.from_pretrained(model_path, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(
                f"failed to load Qwen3-TTS model {model_path!r}: {exc}"
            ) from exc
        self._loaded_model = loaded
        self._loaded_model_key = cache_key
        self._loaded_model_name = model
        return loaded

    def _require_model(self):
        if self._loaded_model is None:
            raise ProviderExecutionError("QwenProvider.preload() was not called")
        return self._loaded_model


def _model_kind(model: str, tts: Any) -> str:
    lower = model.lower()
    model_type = str(getattr(getattr(tts, "model", None), "tts_model_type", "") or "").lower()
    if "customvoice" in lower or model_type == "custom_voice":
        return "custom_voice"
    if "voicedesign" in lower or model_type == "voice_design":
        return "voice_design"
    return "base"


def _loaded_model_kind(tts: Any) -> str:
    raw = str(getattr(getattr(tts, "model", None), "tts_model_type", "") or "").lower()
    normalized = raw.replace("-", "_")
    if normalized in {"custom_voice", "customvoice"}:
        return "custom_voice"
    if normalized in {"voice_design", "voicedesign"}:
        return "voice_design"
    if normalized in {"base", "voice_clone", "voiceclone"}:
        return "base"
    return "unknown"


def _existing_model_path(model: str) -> Path | None:
    explicit = Path(model).expanduser()
    if explicit.is_dir():
        return explicit.resolve()
    cached = qwen_model_dir(model)
    if cached.is_dir():
        return cached.resolve()
    return None


def _model_speakers(tts: Any) -> list[str]:
    candidates: list[Any] = []
    for obj in (tts, getattr(tts, "model", None)):
        if obj is None:
            continue
        for attr in (
            "speakers",
            "speaker_list",
            "voices",
            "voice_list",
            "available_speakers",
            "available_voices",
        ):
            candidates.append(getattr(obj, attr, None))
        for attr in ("spk2info", "speaker_info", "voice_info"):
            value = getattr(obj, attr, None)
            if isinstance(value, Mapping):
                candidates.append(value.keys())
        for method in ("get_speakers", "list_speakers", "get_voices", "list_voices"):
            fn = getattr(obj, method, None)
            if callable(fn):
                try:
                    candidates.append(fn())
                except TypeError:
                    pass

    speakers: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate is None:
            continue
        if isinstance(candidate, Mapping):
            values = candidate.keys()
        elif isinstance(candidate, (str, bytes)):
            values = [candidate]
        else:
            try:
                values = list(candidate)
            except TypeError:
                continue
        for raw in values:
            speaker = str(raw)
            if speaker and speaker not in seen:
                seen.add(speaker)
                speakers.append(speaker)
    return speakers


def _native_custom_voice_batch_key(
    item: Mapping[str, Any],
) -> str | None:
    if item.get("voice_file") is not None or item.get("reference_audio") is not None:
        return None
    return _mapping_fingerprint(item.get("extra_inference_args"))


def _shared_extra_inference_args(items: list[Mapping[str, Any]]) -> dict[str, Any]:
    iterator = iter(items)
    try:
        first = next(iterator)
    except StopIteration:
        return {}

    fingerprint = _mapping_fingerprint(first.get("extra_inference_args"))
    for item in iterator:
        if _mapping_fingerprint(item.get("extra_inference_args")) != fingerprint:
            raise InvalidArgumentError(
                "Qwen native batch requires identical extra_inference_args per group"
            )
    return dict(first.get("extra_inference_args") or {})


def _mapping_fingerprint(value: Any) -> str:
    data = dict(value or {})
    return json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)


def _effective_attn_implementation(
    *,
    device: str,
    requested: str | None,
) -> str | None:
    if requested:
        return requested
    if not _is_cuda_device(device):
        return None
    if importlib_util.find_spec("flash_attn") is None:
        return None
    return "flash_attention_2"


def _is_cuda_device(device: str) -> bool:
    raw = str(device or "").strip().lower()
    return raw == "cuda" or raw.startswith("cuda:")


def _dtype_from_string(value: str | None, torch: Any, device: str):
    raw = (value or "auto").strip().lower()
    if raw == "auto":
        return torch.bfloat16 if "cuda" in device else None
    if raw in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if raw in {"fp16", "float16", "half"}:
        return torch.float16
    if raw in {"fp32", "float32"}:
        return torch.float32
    raise InvalidArgumentError(f"unsupported dtype: {value}")


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _load_prompt_items(path: Path) -> list[Any]:
    torch = _require_torch()
    from qwen_tts import VoiceClonePromptItem

    payload = torch.load(path, map_location="cpu", weights_only=True)
    items = []
    for data in payload.get("items", []):
        item = dict(data)
        if item.get("ref_code") is not None and not torch.is_tensor(item["ref_code"]):
            item["ref_code"] = torch.tensor(item["ref_code"])
        if item.get("ref_spk_embedding") is not None and not torch.is_tensor(item["ref_spk_embedding"]):
            item["ref_spk_embedding"] = torch.tensor(item["ref_spk_embedding"])
        items.append(VoiceClonePromptItem(**item))
    if not items:
        raise InvalidArgumentError(f"voice prompt file is empty: {path}")
    return items


def _write_audio(path: Path, wav: Any, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf = _require_soundfile()
    sf.write(str(path), wav, sample_rate)


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError("torch is not installed") from exc
    return torch


def _require_soundfile():
    try:
        import soundfile as sf
    except ImportError as exc:
        raise MissingDependencyError("soundfile is not installed") from exc
    return sf
