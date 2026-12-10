"""Provider registry and factory."""

from __future__ import annotations

from modoforge_runtime_common.model_command import ModelDownload

from modoforge_tts_cosyvoice_runtime.errors import InvalidArgumentError
from modoforge_tts_cosyvoice_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_cosyvoice_runtime.providers.cosyvoice import CosyVoiceProvider

_TTS_PROVIDERS: dict[str, type[TTSRuntimeProvider]] = {
    "cosyvoice": CosyVoiceProvider,
}


def get_tts_provider(name: str) -> TTSRuntimeProvider:
    cls = _TTS_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown tts provider: {name!r}; "
            f"supported: {sorted(_TTS_PROVIDERS)}"
        )
    return cls()


def download_model(request: ModelDownload) -> None:
    get_tts_provider(request.provider).download_model(model=request.model)
