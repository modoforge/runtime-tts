"""Provider abstractions for the VoxCPM runtime."""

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
        instructions: str | None,
        language: str | None,
        reference_audio: Path | None,
        reference_text: str | None,
        prompt_audio: Path | None,
        prompt_text: str | None,
        cfg_value: float | None,
        inference_timesteps: int | None,
        normalize: bool | None,
        denoise: bool | None,
        retry_badcase: bool | None,
        sample_rate: int | None,
        extra_inference_args: Mapping[str, Any] | None = None,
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
