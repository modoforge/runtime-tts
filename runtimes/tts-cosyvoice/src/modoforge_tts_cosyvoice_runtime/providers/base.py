"""Provider abstractions for the CosyVoice runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping

from modoforge_tts_cosyvoice_runtime.errors import UnsupportedOperationError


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
        mode: str = "auto",
        instructions: str | None = None,
        reference_audio: Path | None = None,
        reference_text: str | None = None,
        sample_rate: int | None = None,
        stream: bool = False,
        speed: float = 1.0,
        text_frontend: bool = True,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None:
        ...

    # Optional capabilities. Default implementations raise so unsupported
    # providers fail with a clear UnsupportedOperationError instead of an
    # AttributeError.
    def voice_convert(
        self,
        *,
        source_audio: Path,
        reference_audio: Path,
        output: Path,
        sample_rate: int | None,
        stream: bool,
        speed: float,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        raise UnsupportedOperationError(
            f"provider {self.name!r} does not implement voice_convert"
        )

    def list_speakers(self, *, model: str, device: str) -> list[str]:
        raise UnsupportedOperationError(
            f"provider {self.name!r} does not implement list_speakers"
        )
