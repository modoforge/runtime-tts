"""Provider abstractions for the GPT-SoVITS runtime."""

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
        reference_audio: Path,
        reference_text: str,
        reference_language: str,
        target_language: str = "auto",
        sample_rate: int | None = None,
        text_split_method: str = "cut0",
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        batch_size: int = 1,
        batch_threshold: float = 0.75,
        split_bucket: bool = True,
        speed: float = 1.0,
        fragment_interval: float = 0.3,
        seed: int = -1,
        parallel_infer: bool = True,
        sample_steps: int | None = None,
        extra_inference_args: Mapping[str, Any] | None = None,
    ) -> None:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None:
        ...
