"""Provider abstractions for the Chatterbox runtime."""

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
        language: str | None,
        sample_rate: int | None,
        exaggeration: float | None,
        cfg_weight: float | None,
        temperature: float | None,
        repetition_penalty: float | None,
        min_p: float | None,
        top_p: float | None,
        top_k: int | None,
        norm_loudness: bool | None,
        seed: int | None,
    ) -> None: ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]: ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None: ...
