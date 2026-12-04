"""Provider abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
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
    ) -> None: ...

    @abstractmethod
    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        reference_audio: Path | None,
        reference_text: str | None,
        sample_rate: int | None,
        speed: float | None,
        engine_options: Mapping[str, Any] | None = None,
    ) -> None: ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]: ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None: ...
