"""Provider registry and factory."""

from __future__ import annotations

from modoforge_tts_kokoro_runtime.errors import InvalidArgumentError
from modoforge_tts_kokoro_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_kokoro_runtime.providers.kokoro import KokoroProvider

_TTS_PROVIDERS: dict[str, type[TTSRuntimeProvider]] = {
    "kokoro": KokoroProvider,
}


def get_tts_provider(name: str) -> TTSRuntimeProvider:
    cls = _TTS_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown tts provider: {name!r}; "
            f"supported: {sorted(_TTS_PROVIDERS)}"
        )
    return cls()


def all_providers() -> dict[str, str]:
    return {name: "tts" for name in _TTS_PROVIDERS}
