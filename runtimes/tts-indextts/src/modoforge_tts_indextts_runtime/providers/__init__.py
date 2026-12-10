"""Provider registry."""

from __future__ import annotations

from modoforge_runtime_common.model_command import ModelDownload

from modoforge_tts_indextts_runtime.errors import InvalidArgumentError
from modoforge_tts_indextts_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_indextts_runtime.providers.engine import IndexTTSProvider

_TTS_PROVIDERS: dict[str, type[TTSRuntimeProvider]] = {
    "indextts": IndexTTSProvider,
}


def get_tts_provider(name: str) -> TTSRuntimeProvider:
    cls = _TTS_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown tts provider: {name!r}; supported: {sorted(_TTS_PROVIDERS)}"
        )
    return cls()


def download_model(request: ModelDownload) -> None:
    get_tts_provider(request.provider).download_model(model=request.model)
