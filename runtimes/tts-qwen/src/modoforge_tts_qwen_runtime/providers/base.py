"""Provider abstractions for the Qwen3-TTS runtime."""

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
    ) -> None:
        ...

    @abstractmethod
    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        voice: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        reference_audio: Path | None = None,
        reference_text: str | None = None,
        voice_file: Path | None = None,
        sample_rate: int | None = None,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        ...

    @abstractmethod
    def create_voice_prompt(
        self,
        *,
        model: str,
        device: str,
        reference_audio: Path,
        reference_text: str | None,
        x_vector_only: bool,
        output: Path,
    ) -> None:
        ...

    def inspect_model(
        self,
        *,
        model: str,
        device: str,
        dtype: str | None = None,
        attn_implementation: str | None = None,
    ) -> dict[str, Any]:  # pragma: no cover - optional provider capability
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str) -> None:
        ...
