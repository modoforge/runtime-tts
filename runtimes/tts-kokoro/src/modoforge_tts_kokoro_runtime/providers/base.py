"""Provider abstractions for the Kokoro runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping


class TTSRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None:
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(
        self,
        *,
        model: str,
        device: str,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        ...

    def list_voices(self, *, model: str) -> list[str]:  # pragma: no cover - default
        raise NotImplementedError

    def freeze_voice(
        self,
        *,
        model: str,
        device: str,
        voice: str | None,
        blend: str | None,
        output: Path,
    ) -> None:  # pragma: no cover - default
        raise NotImplementedError
