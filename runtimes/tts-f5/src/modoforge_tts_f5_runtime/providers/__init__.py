"""Provider registry."""

from __future__ import annotations

from modoforge_runtime_common.model_command import ModelDownload

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_tts_f5_runtime.providers.engine import F5TTSProvider

_TTS_PROVIDERS: dict[str, type[F5TTSProvider]] = {
    "f5-tts": F5TTSProvider,
}


def get_tts_provider(name: str) -> F5TTSProvider:
    cls = _TTS_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown tts provider: {name!r}; supported: {sorted(_TTS_PROVIDERS)}"
        )
    return cls()


def download_model(request: ModelDownload) -> None:
    get_tts_provider(request.provider).download_model(model=request.model)
