"""Provider registry and factory."""

from __future__ import annotations

from modoforge_runtime_common.model_command import ModelDownload

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_tts_kokoro_runtime.providers.kokoro import KokoroProvider

_TTS_PROVIDERS: dict[str, type[KokoroProvider]] = {
    "kokoro": KokoroProvider,
}


def get_tts_provider(name: str) -> KokoroProvider:
    cls = _TTS_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown tts provider: {name!r}; "
            f"supported: {sorted(_TTS_PROVIDERS)}"
        )
    return cls()


def download_model(request: ModelDownload) -> None:
    get_tts_provider(request.provider).download_model(model=request.model, progress=request.progress)
