"""GPT-SoVITS v4 provider.

This provider drives the upstream GPT-SoVITS v4 inference stack
(``GPT_SoVITS.TTS_infer_pack.TTS``). It also tolerates v2 / v2Pro /
v2ProPlus / v3 checkpoints — the upstream ``TTS_Config`` auto-detects
the model version from the SoVITS weight, and the dispatcher inside
``TTS.run`` adapts to vocoder / non-vocoder paths.

The upstream repository is not a PyPI package and must be checked out
under ``<install_root>/third_party/GPT-SoVITS`` (with the corresponding
pretrained bundle under ``$MODOFORGE_MODELS_DIR/tts_gpt_sovits/pretrained``).
The runtime CLI prepends the source tree to ``sys.path`` before dispatch so
the entry points become importable.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any, Mapping
import urllib.parse
import urllib.request

from modoforge_tts_gpt_sovits_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
    UnsupportedOperationError,
)
from modoforge_tts_gpt_sovits_runtime.runtime import (
    gpt_sovits_pretrained_dir,
    gpt_sovits_source_root,
)
from modoforge_tts_gpt_sovits_runtime.providers.base import TTSRuntimeProvider


# Mapping from public language codes to upstream codes accepted by
# ``GPT_SoVITS.TTS_infer_pack.TTS``. Upstream codes (``all_zh`` etc.)
# are passed through verbatim so callers that already speak the
# upstream vocabulary do not need a second translation layer.
_LANG_MAP = {
    "zh": "all_zh",
    "en": "en",
    "ja": "all_ja",
    "ko": "all_ko",
    "yue": "all_yue",
    "auto": "auto",
    "auto_yue": "auto_yue",
}
_PASSTHROUGH_LANGS = {
    "all_zh", "all_ja", "all_ko", "all_yue", "zh", "en", "ja", "ko", "yue",
    "auto", "auto_yue",
}
_V4_BUNDLE_FILES = (
    "chinese-hubert-base/config.json",
    "chinese-hubert-base/preprocessor_config.json",
    "chinese-hubert-base/pytorch_model.bin",
    "chinese-roberta-wwm-ext-large/config.json",
    "chinese-roberta-wwm-ext-large/pytorch_model.bin",
    "chinese-roberta-wwm-ext-large/tokenizer.json",
    "gsv-v4-pretrained/s2Gv4.pth",
    "gsv-v4-pretrained/vocoder.pth",
    "s1v3.ckpt",
    "sv/pretrained_eres2netv2w24s4ep4.ckpt",
)


class GPTSoVITSV4Provider(TTSRuntimeProvider):
    name = "gpt-sovits"

    def __init__(self) -> None:
        self._engine: Any | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        del model
        gpt_model = _require_file(load_options.get("gpt_model"), "gpt_model")
        sovits_model = _require_file(load_options.get("sovits_model"), "sovits_model")
        TTS, TTS_Config = self._require_tts_pipeline()
        try:
            is_half = (
                bool(load_options["fp16"])
                if load_options.get("fp16") is not None
                else device.startswith("cuda")
            )
            pretrained = gpt_sovits_pretrained_dir()
            config = TTS_Config(
                {
                    "version": "v4",
                    "custom": {
                        "device": device,
                        "is_half": is_half,
                        "t2s_weights_path": str(gpt_model),
                        "vits_weights_path": str(sovits_model),
                        "bert_base_path": str(
                            pretrained / "chinese-roberta-wwm-ext-large"
                        ),
                        "cnhuhbert_base_path": str(
                            pretrained / "chinese-hubert-base"
                        ),
                    },
                }
            )
            engine = TTS(config)
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"gpt-sovits preload failed: {exc}") from exc
        self._engine = engine

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        reference_audio: Path,
        reference_text: str,
        reference_language: str,
        target_language: str = "auto",
        sample_rate: int | None = None,
        text_split_method: str = "cut0",
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        batch_size: int = 1,
        batch_threshold: float = 0.75,
        split_bucket: bool = True,
        speed: float = 1.0,
        fragment_interval: float = 0.3,
        seed: int = -1,
        parallel_infer: bool = True,
        sample_steps: int | None = None,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")
        if not reference_text:
            raise InvalidArgumentError("reference_text must not be empty")

        engine = self._require_engine()

        try:
            request: dict[str, Any] = {
                "text": text,
                "text_lang": _resolve_lang(target_language),
                "ref_audio_path": str(reference_audio),
                "prompt_text": reference_text,
                "prompt_lang": _resolve_lang(reference_language),
                "top_k": top_k,
                "top_p": top_p,
                "temperature": temperature,
                "text_split_method": text_split_method,
                "batch_size": batch_size,
                "batch_threshold": batch_threshold,
                "speed_factor": speed,
                "split_bucket": split_bucket,
                "return_fragment": False,
                "fragment_interval": fragment_interval,
                "seed": seed,
                "parallel_infer": parallel_infer,
                "repetition_penalty": repetition_penalty,
            }
            if sample_steps is not None:
                request["sample_steps"] = sample_steps
            if extra_inference_args:
                request.update(dict(extra_inference_args))

            stream = engine.run(request)
            sr = sample_rate
            chunks = []
            for piece in stream:
                piece_sr, audio = piece if isinstance(piece, tuple) else (None, piece)
                if sr is None and piece_sr is not None:
                    sr = int(piece_sr)
                chunks.append(audio)
            if not chunks:
                raise ProviderExecutionError("gpt-sovits produced no audio")

            wav = self._concat(chunks)
        except (InvalidArgumentError, UnsupportedOperationError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"gpt-sovits failed: {exc}") from exc

        output.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav, output, sample_rate=int(sr or 48000))

    def _require_engine(self):
        if self._engine is None:
            raise ProviderExecutionError("GPTSoVITSV4Provider.preload() was not called")
        return self._engine

    def health_check(self) -> tuple[bool, str]:
        if not gpt_sovits_source_root().is_dir():
            return False, (
                f"GPT-SoVITS source not found at {gpt_sovits_source_root()}; "
                "clone the upstream repo into third_party/GPT-SoVITS"
            )
        try:
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS  # noqa: F401
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS_Config  # noqa: F401
        except ImportError as exc:
            return False, f"GPT-SoVITS not importable: {exc}"
        return True, "gpt-sovits v4 available"

    def download_model(self, *, model: str, device: str) -> None:
        del device
        if model != "gpt-sovits-v4":
            raise InvalidArgumentError(
                f"unsupported gpt-sovits model: {model!r}; expected 'gpt-sovits-v4'"
            )
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id="lj1995/GPT-SoVITS",
                local_dir=str(gpt_sovits_pretrained_dir()),
                allow_patterns=list(_V4_BUNDLE_FILES),
            )
        except Exception as exc:  # noqa: BLE001
            try:
                _download_v4_bundle_direct()
            except Exception as direct_exc:  # noqa: BLE001
                raise ProviderExecutionError(
                    "gpt-sovits v4 model download failed via Hub client "
                    f"({exc}) and direct resolve ({direct_exc})"
                ) from direct_exc

    # ── Internal helpers ───────────────────────────────────────────

    def _require_tts_pipeline(self):
        try:
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "GPT-SoVITS is not importable; ensure third_party/GPT-SoVITS "
                "is checked out and the [gpt-sovits] extra is installed"
            ) from exc
        return TTS, TTS_Config

    @staticmethod
    def _concat(chunks: list):
        import numpy as np  # type: ignore

        arrays = []
        for chunk in chunks:
            try:
                import torch  # type: ignore

                if isinstance(chunk, torch.Tensor):
                    chunk = chunk.detach().cpu().numpy()
            except ImportError:
                pass
            arrays.append(np.asarray(chunk))
        return np.concatenate(arrays, axis=-1)

    @staticmethod
    def _write_wav(wav, output_path: Path, *, sample_rate: int) -> None:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        wav = np.asarray(wav)
        if wav.ndim > 1 and wav.shape[0] in (1, 2):
            wav = wav.T
        sf.write(output_path, wav, sample_rate)


def _resolve_lang(code: str) -> str:
    if code is None:
        raise InvalidArgumentError("language code must not be None")
    if code not in _PASSTHROUGH_LANGS:
        raise InvalidArgumentError(
            f"unsupported language code: {code!r}; "
            f"expected one of {sorted(_PASSTHROUGH_LANGS)}"
        )
    return _LANG_MAP.get(code, code)


def _require_file(value: Any, label: str) -> Path:
    if value is None:
        raise InvalidArgumentError(f"{label} is required in load_options")
    path = Path(str(value))
    if not path.is_file():
        raise InvalidArgumentError(f"{label} does not exist: {path}")
    return path


def _download_v4_bundle_direct() -> None:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    target_root = gpt_sovits_pretrained_dir()
    for relative_path in _V4_BUNDLE_FILES:
        target = target_root / relative_path
        if target.is_file() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded_path = urllib.parse.quote(relative_path, safe="/")
        url = f"{endpoint}/lj1995/GPT-SoVITS/resolve/main/{encoded_path}?download=true"
        temporary = target.with_name(f".{target.name}.part")
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
