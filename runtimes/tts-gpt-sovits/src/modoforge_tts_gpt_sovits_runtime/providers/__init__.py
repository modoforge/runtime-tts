"""Provider registry and factory."""

from __future__ import annotations

from modoforge_tts_gpt_sovits_runtime.errors import InvalidArgumentError
from modoforge_tts_gpt_sovits_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_gpt_sovits_runtime.providers.gpt_sovits_v4 import GPTSoVITSV4Provider

_TTS_PROVIDERS: dict[str, type[TTSRuntimeProvider]] = {
    "gpt-sovits": GPTSoVITSV4Provider,
}


def get_tts_provider(name: str) -> TTSRuntimeProvider:
    cls = _TTS_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown tts provider: {name!r}; "
            f"supported: {sorted(_TTS_PROVIDERS)}"
        )
    return cls()
