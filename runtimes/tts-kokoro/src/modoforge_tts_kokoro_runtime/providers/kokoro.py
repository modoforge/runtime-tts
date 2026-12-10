"""Kokoro-82M native PyTorch provider.

This provider uses the upstream ``kokoro`` package directly. Assets are stored
in the native Hugging Face layout
under ``$MODOFORGE_MODELS_DIR/tts_kokoro/<model-stem>/``:

* ``config.json``
* ``model.pth``
* ``voices/<voice>.pt``

Kokoro does not support reference-audio cloning, but its fixed voice presets
are style tensors that can be selected, linearly blended and saved as portable
``.pt`` voice profiles.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from modoforge_runtime_protocol.commands import MODELS_PULL

from modoforge_tts_kokoro_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_kokoro_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_kokoro_runtime.runtime import kokoro_model_dir

_KOKORO_82M_V10_VOICES: tuple[str, ...] = (
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica",
    "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa", "bf_alice", "bf_emma",
    "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george",
    "bm_lewis", "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro",
    "jm_kumo", "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
    "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang", "ef_dora",
    "em_alex", "em_santa", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega",
    "hm_psi", "if_sara", "im_nicola", "pf_dora", "pm_alex", "pm_santa",
)

_KOKORO_82M_V11_ZH_VOICES: tuple[str, ...] = (
    "af_maple", "af_sol", "bf_vale",
    "zf_001", "zf_002", "zf_003", "zf_004", "zf_005", "zf_006", "zf_007",
    "zf_008", "zf_017", "zf_018", "zf_019", "zf_021", "zf_022", "zf_023",
    "zf_024", "zf_026", "zf_027", "zf_028", "zf_032", "zf_036", "zf_038",
    "zf_039", "zf_040", "zf_042", "zf_043", "zf_044", "zf_046", "zf_047",
    "zf_048", "zf_049", "zf_051", "zf_059", "zf_060", "zf_067", "zf_070",
    "zf_071", "zf_072", "zf_073", "zf_074", "zf_075", "zf_076", "zf_077",
    "zf_078", "zf_079", "zf_083", "zf_084", "zf_085", "zf_086", "zf_087",
    "zf_088", "zf_090", "zf_092", "zf_093", "zf_094", "zf_099",
    "zm_009", "zm_010", "zm_011", "zm_012", "zm_013", "zm_014", "zm_015",
    "zm_016", "zm_020", "zm_025", "zm_029", "zm_030", "zm_031", "zm_033",
    "zm_034", "zm_035", "zm_037", "zm_041", "zm_045", "zm_050", "zm_052",
    "zm_053", "zm_054", "zm_055", "zm_056", "zm_057", "zm_058", "zm_061",
    "zm_062", "zm_063", "zm_064", "zm_065", "zm_066", "zm_068", "zm_069",
    "zm_080", "zm_081", "zm_082", "zm_089", "zm_091", "zm_095", "zm_096",
    "zm_097", "zm_098", "zm_100",
)

_PUBLISHED_ASSETS: dict[str, dict[str, Any]] = {
    "hexgrad/Kokoro-82M": {
        "repo_id": "hexgrad/Kokoro-82M",
        "model_file": "kokoro-v1_0.pth",
        "config_file": "config.json",
        "voices_files": tuple(
            f"voices/{voice}.pt" for voice in _KOKORO_82M_V10_VOICES
        ),
        "voices": _KOKORO_82M_V10_VOICES,
        "default_lang": "en-us",
    },
    "hexgrad/Kokoro-82M-v1.1-zh": {
        "repo_id": "hexgrad/Kokoro-82M-v1.1-zh",
        "model_file": "kokoro-v1_1-zh.pth",
        "config_file": "config.json",
        "voices_files": tuple(
            f"voices/{voice}.pt" for voice in _KOKORO_82M_V11_ZH_VOICES
        ),
        "voices": _KOKORO_82M_V11_ZH_VOICES,
        "default_lang": "cmn",
    },
}

_ENGINE_OPTION_KEYS: tuple[str, ...] = (
    "trim_silence",
    "is_phonemes",
    "blend",
    "voice_file",
    "vocab_config",
    "espeak_lib",
    "espeak_data",
)

_KOKORO_LANGUAGE_ALIASES: dict[str, str] = {
    "cmn": "cmn", "cmn-cn": "cmn", "cmn-hans": "cmn", "cmn-hant": "cmn",
    "zh": "cmn", "zh-cn": "cmn", "zh-hans": "cmn", "zh-hans-cn": "cmn",
    "zh-hans-sg": "cmn", "zh-hant": "cmn", "zh-tw": "cmn", "zho": "cmn",
    "chi": "cmn", "mandarin": "cmn", "en": "en-us", "en-us": "en-us",
    "en-gb": "en-gb", "en-uk": "en-gb", "ja": "ja", "jp": "ja", "jpn": "ja",
    "es": "es", "es-es": "es", "fr": "fr-fr", "fr-fr": "fr-fr", "hi": "hi",
    "hin": "hi", "it": "it", "ita": "it", "pt": "pt-br", "pt-br": "pt-br",
}

_LANGUAGE_TO_KOKORO_CODE: dict[str, str] = {
    "en-us": "a",
    "en-gb": "b",
    "es": "e",
    "fr-fr": "f",
    "hi": "h",
    "it": "i",
    "ja": "j",
    "pt-br": "p",
    "cmn": "z",
}

_KOKORO_WARNING_FILTERS: tuple[tuple[str, type[Warning]], ...] = (
    (
        r"dropout option adds dropout after all but last recurrent layer, "
        r"so non-zero dropout expects num_layers greater than 1.*",
        UserWarning,
    ),
    (
        r"`torch\.nn\.utils\.weight_norm` is deprecated in favor of "
        r"`torch\.nn\.utils\.parametrizations\.weight_norm`.*",
        FutureWarning,
    ),
    (
        r"pkg_resources is deprecated as an API.*",
        UserWarning,
    ),
)


@dataclass
class _NativeKokoroEngine:
    repo_id: str
    model: Any
    voices_dir: Path
    pipelines: dict[str, Any] = field(default_factory=dict)


@contextmanager
def _quiet_known_upstream_warnings():
    with warnings.catch_warnings():
        for message, category in _KOKORO_WARNING_FILTERS:
            warnings.filterwarnings("ignore", message=message, category=category)
        yield


class KokoroProvider(TTSRuntimeProvider):
    name = "kokoro"

    def __init__(self) -> None:
        self._engine: _NativeKokoroEngine | None = None
        self._default_language: str = "en-us"

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        self._apply_environment_overrides(device=device, options=load_options)
        model_path, config_path, voices_dir = self._resolve_assets(model)
        vocab_override = load_options.get("vocab_config")
        if vocab_override is not None:
            config_path = self._require_abs_existing(str(vocab_override), "vocab-config")
        self._engine = self._load_engine(
            model_id=model,
            model_path=model_path,
            config_path=config_path,
            voices_dir=voices_dir,
            device=device,
        )
        self._default_language = str(
            self._asset_spec(model).get("default_lang") or "en-us"
        )

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        voice: str | None = None,
        language: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
        engine_options: Mapping[str, Any] | None = None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")

        opts = dict(engine_options or {})
        if "vocab_config" in opts or "espeak_lib" in opts or "espeak_data" in opts:
            raise InvalidArgumentError(
                "Kokoro environment/model load options must be supplied at preload"
            )
        engine = self._require_engine()
        voice_input = self._resolve_voice(
            engine,
            voice=voice,
            blend=opts.get("blend"),
            voice_file=opts.get("voice_file"),
        )

        lang = _normalize_kokoro_language(
            language,
            default=self._default_language,
        )
        pipeline = self._pipeline_for(engine, lang_code=_language_to_kokoro_code(lang))

        try:
            actual_speed = float(speed) if speed is not None else 1.0
            if bool(opts.get("is_phonemes", False)):
                generator = pipeline.generate_from_tokens(
                    text,
                    voice=voice_input,
                    speed=actual_speed,
                )
            else:
                generator = pipeline(
                    text,
                    voice=voice_input,
                    speed=actual_speed,
                    split_pattern=r"\n+",
                )
            audio = self._collect_audio(
                generator,
                trim_silence=bool(opts.get("trim_silence", True)),
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"kokoro failed: {exc}") from exc

        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(audio, output, sample_rate=sample_rate or 24000)

    def _require_engine(self) -> _NativeKokoroEngine:
        if self._engine is None:
            raise ProviderExecutionError("KokoroProvider.preload() was not called")
        return self._engine

    def health_check(self) -> tuple[bool, str]:
        try:
            import kokoro  # noqa: F401
        except ImportError as exc:
            return False, f"kokoro not importable: {exc}"
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            return False, f"torch not importable: {exc}"
        try:
            import misaki.zh  # noqa: F401
        except ImportError as exc:
            return False, f"misaki[zh] not importable: {exc}"
        espeak_ok, espeak_message = _bundled_espeak_status()
        if not espeak_ok:
            return False, espeak_message
        return True, f"kokoro available ({espeak_message})"

    def download_model(
        self,
        *,
        model: str,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface-hub is not installed; install with extras [kokoro]"
            ) from exc

        spec = self._asset_spec(model)
        repo_id = str(spec["repo_id"])
        target_dir = kokoro_model_dir(model)
        target_dir.mkdir(parents=True, exist_ok=True)

        downloads: list[tuple[str, Path]] = [
            (str(spec["config_file"]), target_dir / "config.json"),
            (str(spec["model_file"]), target_dir / "model.pth"),
        ]
        for filename in tuple(spec.get("voices_files") or ()):
            downloads.append((str(filename), target_dir / filename))

        total = len(downloads)
        for index, (filename, dest) in enumerate(downloads, start=1):
            label = f"asset {index}/{total} {filename}"
            if dest.is_file() and dest.stat().st_size > 0:
                if progress:
                    progress(f"{label}: exists")
                continue
            if progress:
                progress(f"{label}: downloading")
            self._download_hf_asset(
                hf_hub_download=hf_hub_download,
                repo_id=repo_id,
                filename=filename,
                destination=dest,
                progress=progress,
                label=label,
            )
            if progress:
                progress(f"{label}: ready")

    def list_voices(self, *, model: str) -> list[str]:
        return list(self._asset_spec(model)["voices"])

    def freeze_voice(
        self,
        *,
        model: str,
        device: str,
        voice: str | None,
        blend: str | None,
        output: Path,
    ) -> None:
        self._apply_environment_overrides(device=device, options={})
        _model_path, _config_path, voices_dir = self._resolve_assets(model)
        engine = _NativeKokoroEngine(repo_id=model, model=None, voices_dir=voices_dir)

        if blend:
            style = self._mix_voices(engine, blend)
        elif voice:
            style = self._load_preset_tensor(engine, voice)
        else:
            raise InvalidArgumentError("freeze_voice requires --voice or --blend")

        output.parent.mkdir(parents=True, exist_ok=True)
        self._save_voice_file(style, output)

    @staticmethod
    def _asset_spec(model: str) -> dict[str, Any]:
        try:
            return _PUBLISHED_ASSETS[model]
        except KeyError as exc:
            raise InvalidArgumentError(
                f"kokoro does not know the native assets for model {model!r}"
            ) from exc

    @staticmethod
    def _materialize_downloaded_asset(source: Path, destination: Path) -> None:
        source = source.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if destination.exists() and destination.samefile(source):
                return
        except OSError:
            pass
        if destination.exists():
            destination.unlink()
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    def _download_hf_asset(
        self,
        *,
        hf_hub_download,
        repo_id: str,
        filename: str,
        destination: Path,
        progress: Callable[[str], None] | None = None,
        label: str,
    ) -> None:
        try:
            local = hf_hub_download(repo_id=repo_id, filename=filename)
        except Exception as hub_exc:  # noqa: BLE001
            if progress:
                progress(f"{label}: huggingface_hub failed; trying direct resolve")
            self._download_hf_asset_direct(
                repo_id=repo_id,
                filename=filename,
                destination=destination,
                hub_exc=hub_exc,
                progress=progress,
                label=label,
            )
            return
        self._materialize_downloaded_asset(Path(local), destination)

    @staticmethod
    def _download_hf_asset_direct(
        *,
        repo_id: str,
        filename: str,
        destination: Path,
        hub_exc: Exception,
        progress: Callable[[str], None] | None = None,
        label: str,
    ) -> None:
        endpoint = (
            os.environ.get("MODOFORGE_HF_ENDPOINT")
            or os.environ.get("HF_ENDPOINT")
            or "https://huggingface.co"
        ).rstrip("/")
        quoted_filename = urllib.parse.quote(filename, safe="/")
        url = f"{endpoint}/{repo_id}/resolve/main/{quoted_filename}"
        timeout = float(os.environ.get("MODOFORGE_HF_DOWNLOAD_TIMEOUT", "120"))
        retries = int(os.environ.get("MODOFORGE_HF_DOWNLOAD_RETRIES", "8"))
        if retries < 1:
            retries = 1
        if progress:
            progress(f"{label}: direct GET {url}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        direct_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            offset = partial.stat().st_size if partial.is_file() else 0
            headers = {"User-Agent": "modoforge-tts-kokoro-runtime"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = getattr(response, "status", 200)
                    if status >= 400:
                        raise urllib.error.HTTPError(
                            url, status, f"HTTP status {status}", hdrs=None, fp=None,
                        )
                    mode = "ab" if offset and status == 206 else "wb"
                    with partial.open(mode) as output:
                        shutil.copyfileobj(response, output)
                partial.replace(destination)
                return
            except Exception as exc:  # noqa: BLE001
                direct_exc = exc
                if attempt < retries:
                    if progress:
                        resume = (
                            f" from byte {partial.stat().st_size}"
                            if partial.is_file() and partial.stat().st_size > 0
                            else ""
                        )
                        progress(
                            f"{label}: direct GET attempt {attempt} failed; "
                            f"retrying{resume}"
                        )
                    time.sleep(min(2 ** (attempt - 1), 16))
        assert direct_exc is not None
        raise ProviderExecutionError(
            "failed to download native Kokoro asset "
            f"{repo_id}/{filename}; huggingface_hub failed with "
            f"{hub_exc.__class__.__name__}: {hub_exc}; direct GET failed with "
            f"{direct_exc.__class__.__name__}: {direct_exc}. "
            "Check network/proxy settings, set HF_ENDPOINT for a compatible "
            "Hugging Face mirror, or pre-populate the runtime cache."
        ) from hub_exc

    def _resolve_assets(self, model: str) -> tuple[Path, Path, Path]:
        self._asset_spec(model)
        target_dir = kokoro_model_dir(model)
        model_path = target_dir / "model.pth"
        config_path = target_dir / "config.json"
        voices_dir = target_dir / "voices"
        if not model_path.is_file() or not config_path.is_file() or not voices_dir.is_dir():
            raise InvalidArgumentError(
                f"kokoro native assets not found under {target_dir}; "
                f"run `{' '.join(MODELS_PULL.argv(provider='kokoro', model=model))}` first"
            )
        return model_path, config_path, voices_dir

    @staticmethod
    def _apply_environment_overrides(
        *, device: str, options: Mapping[str, Any]
    ) -> None:
        normalized = (device or "").lower().split(":", 1)[0]
        if normalized == "mps":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        espeak_lib = options.get("espeak_lib")
        if espeak_lib:
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = str(espeak_lib)
        espeak_data = options.get("espeak_data")
        if espeak_data:
            os.environ["ESPEAK_DATA_PATH"] = str(espeak_data)

    @staticmethod
    def _load_engine(
        *,
        model_id: str,
        model_path: Path,
        config_path: Path,
        voices_dir: Path,
        device: str,
    ) -> _NativeKokoroEngine:
        try:
            from kokoro import KModel  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "kokoro is not importable; install with extras [kokoro]"
            ) from exc

        torch_device = _resolve_torch_device(device)
        try:
            with _quiet_known_upstream_warnings():
                model = KModel(
                    repo_id=model_id,
                    config=str(config_path),
                    model=str(model_path),
                ).to(torch_device).eval()
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"failed to load kokoro model: {exc}") from exc
        return _NativeKokoroEngine(repo_id=model_id, model=model, voices_dir=voices_dir)

    @staticmethod
    def _pipeline_for(engine: _NativeKokoroEngine, *, lang_code: str):
        pipeline = engine.pipelines.get(lang_code)
        if pipeline is not None:
            return pipeline
        try:
            from kokoro import KPipeline  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "kokoro is not importable; install with extras [kokoro]"
            ) from exc
        en_callable = KokoroProvider._zh_english_callable(lang_code)
        KokoroProvider._quiet_jieba_logs(lang_code)
        kwargs: dict[str, Any] = {
            "lang_code": lang_code,
            "repo_id": engine.repo_id,
            "model": engine.model,
        }
        if en_callable is not None:
            kwargs["en_callable"] = en_callable
        with _quiet_known_upstream_warnings():
            pipeline = KPipeline(**kwargs)
        engine.pipelines[lang_code] = pipeline
        return pipeline

    @staticmethod
    def _zh_english_callable(lang_code: str):
        if lang_code != "z":
            return None
        try:
            from misaki.espeak import EspeakG2P  # type: ignore
        except Exception:  # noqa: BLE001
            return None

        try:
            english_g2p = EspeakG2P(language="en-us")
        except Exception:  # noqa: BLE001
            return None

        def _call(text: str) -> str:
            phonemes, _tokens = english_g2p(text)
            return str(phonemes or "")

        return _call

    @staticmethod
    def _quiet_jieba_logs(lang_code: str) -> None:
        if lang_code != "z":
            return
        try:
            with _quiet_known_upstream_warnings():
                import jieba  # type: ignore
        except Exception:  # noqa: BLE001
            return
        try:
            jieba.setLogLevel(logging.WARNING)
        except AttributeError:
            pass

    def _resolve_voice(
        self,
        engine: _NativeKokoroEngine,
        *,
        voice: str | None,
        blend: str | None,
        voice_file: str | None,
    ):
        provided = sum(1 for value in (voice, blend, voice_file) if value)
        if provided == 0:
            raise InvalidArgumentError(
                "kokoro synthesize requires --voice, --blend or --voice-file"
            )
        if provided > 1:
            raise InvalidArgumentError(
                "--voice, --blend and --voice-file are mutually exclusive"
            )

        if voice_file:
            return self._load_voice_file(str(voice_file))
        if blend:
            return self._mix_voices(engine, str(blend))
        return str(self._voice_path(engine, str(voice)))

    @staticmethod
    def _voice_path(engine: _NativeKokoroEngine, voice: str) -> Path:
        path = engine.voices_dir / f"{voice}.pt"
        if not path.is_file():
            available = sorted(item.stem for item in engine.voices_dir.glob("*.pt"))
            raise InvalidArgumentError(
                f"voice {voice!r} not found; available voices: {available[:5]}..."
            )
        return path

    def _load_preset_tensor(self, engine: _NativeKokoroEngine, voice: str):
        return self._load_torch_voice_tensor(self._voice_path(engine, voice))

    @staticmethod
    def _load_torch_voice_tensor(path: Path):
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError("torch is required") from exc
        try:
            try:
                tensor = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                tensor = torch.load(path, map_location="cpu")
        except Exception as exc:  # noqa: BLE001
            raise InvalidArgumentError(f"failed to load voice tensor {path}: {exc}") from exc
        if not torch.is_tensor(tensor):
            raise InvalidArgumentError(f"voice file did not contain a torch tensor: {path}")
        return tensor.detach().cpu().float()

    @staticmethod
    def _load_voice_file(path: str):
        voice_path = Path(path)
        if not voice_path.is_absolute():
            raise InvalidArgumentError(f"--voice-file must be an absolute path: {path}")
        if not voice_path.is_file():
            raise InvalidArgumentError(f"--voice-file does not exist: {path}")
        if voice_path.suffix != ".pt":
            raise InvalidArgumentError(f"--voice-file must be a native .pt file: {path}")
        return KokoroProvider._load_torch_voice_tensor(voice_path)

    def _mix_voices(self, engine: _NativeKokoroEngine, spec: str):
        components = _parse_blend_spec(spec)
        styles = []
        weights = []
        for name, weight in components:
            styles.append(self._load_preset_tensor(engine, name))
            weights.append(float(weight))

        total = sum(weights)
        if total <= 0:
            raise InvalidArgumentError("blend weights must sum to a positive number")
        normed = [weight / total for weight in weights]
        blended = sum(style * weight for style, weight in zip(styles, normed))
        return blended.float()

    @staticmethod
    def _save_voice_file(style, output: Path) -> None:
        if output.suffix != ".pt":
            raise InvalidArgumentError(f"voice output must use .pt suffix: {output}")
        import torch  # type: ignore

        torch.save(style.detach().cpu().float(), output)

    @staticmethod
    def _collect_audio(generator, *, trim_silence: bool):
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError("torch is required") from exc

        chunks = []
        for result in generator:
            audio = getattr(result, "audio", None)
            if audio is None and isinstance(result, tuple) and len(result) >= 3:
                audio = result[2]
            if audio is None:
                continue
            chunks.append(torch.as_tensor(audio).detach().cpu().float().flatten())

        if not chunks:
            raise ProviderExecutionError("kokoro produced no audio")
        audio = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        if trim_silence:
            audio = _trim_silence(audio)
        return audio.numpy()

    @staticmethod
    def _write_wav(audio, output_path: Path, *, sample_rate: int) -> None:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        wav = np.asarray(audio)
        if wav.ndim > 1 and wav.shape[0] in (1, 2):
            wav = wav.T
        sf.write(output_path, wav, sample_rate)

    @staticmethod
    def _require_abs_existing(value: str, label: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            raise InvalidArgumentError(f"--{label} must be an absolute path: {value}")
        if not path.is_file():
            raise InvalidArgumentError(f"--{label} does not exist: {path}")
        return path


def _bundled_espeak_status() -> tuple[bool, str]:
    try:
        import espeakng_loader  # type: ignore
    except ImportError as exc:
        return False, f"bundled espeak-ng loader not importable: {exc}"

    library = Path(espeakng_loader.get_library_path())
    data = Path(espeakng_loader.get_data_path())
    if not library.is_file():
        return False, f"bundled espeak-ng library not found: {library}"
    if not data.is_dir():
        return False, f"bundled espeak-ng data not found: {data}"
    return True, f"bundled espeak-ng: {library}"


_BLEND_ITEM_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*(?:=\s*([0-9]*\.?[0-9]+))?\s*$")


def _parse_blend_spec(spec: str) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []
    parts = [part for part in spec.split(",") if part.strip()]
    if not parts:
        raise InvalidArgumentError("--blend must contain at least one voice")
    for part in parts:
        match = _BLEND_ITEM_RE.match(part)
        if not match:
            raise InvalidArgumentError(
                f"invalid --blend component {part!r}; expected 'name=weight'"
            )
        name = match.group(1)
        weight = float(match.group(2)) if match.group(2) else 1.0
        items.append((name, weight))
    return items


def _normalize_kokoro_language(language: str | None, *, default: str) -> str:
    raw = language if language is not None else default
    key = raw.strip().lower().replace("_", "-")
    if not key:
        key = default.strip().lower().replace("_", "-") or "en-us"
    return _KOKORO_LANGUAGE_ALIASES.get(key, key)


def _language_to_kokoro_code(language: str) -> str:
    try:
        return _LANGUAGE_TO_KOKORO_CODE[language]
    except KeyError as exc:
        raise InvalidArgumentError(
            f"unsupported kokoro language {language!r}; supported: "
            f"{sorted(_LANGUAGE_TO_KOKORO_CODE)}"
        ) from exc


def _resolve_torch_device(device: str | None) -> str:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError("torch is required") from exc

    raw = (device or "cpu").strip().lower()
    head = raw.split(":", 1)[0]
    if head in ("cpu", ""):
        return "cpu"
    if head == "cuda":
        if not torch.cuda.is_available():
            raise InvalidArgumentError("CUDA requested but torch.cuda is not available")
        return raw
    if head == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise InvalidArgumentError("MPS requested but torch MPS is not available")
        return "mps"
    raise InvalidArgumentError(
        f"unsupported device {device!r}; supported: cpu, cuda, cuda:N, mps"
    )


def _trim_silence(audio, *, threshold: float = 1e-5):
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError("torch is required") from exc
    mask = torch.abs(audio) > threshold
    if not torch.any(mask):
        return audio
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return audio[int(indices[0]) : int(indices[-1]) + 1]


__all__ = ["KokoroProvider", "_ENGINE_OPTION_KEYS", "_parse_blend_spec"]
