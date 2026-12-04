"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "gpt-sovits-v4"
MODEL_FAMILIES: tuple[str, ...] = ()

TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "style_control",
    "generation_control",
    "audio_boundary_control",
]

_GPT_SOVITS_LANGUAGES: list[str] = ["zh", "en", "ja", "ko", "yue"]
_GPT_SOVITS_LANGUAGE_MODES: list[str] = ["auto", "auto_yue"]
_GPT_SOVITS_LANGUAGE_ALIASES: list[str] = [
    "all_zh", "all_ja", "all_ko", "all_yue",
]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "gpt-sovits",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 48000,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": [],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "gpt-sovits-v4",
                "status": "validated",
                "license": "MIT",
                "source": "https://github.com/RVC-Boss/GPT-SoVITS",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "few_shot_training_data_rights",
                    "cross_lingual_impersonation",
                    "reference_audio_privacy",
                ],
                "capabilities": ["tts", "voice_cloning"],
                "tts_capabilities": list(TTS_CAPABILITIES),
                "supported_languages": list(_GPT_SOVITS_LANGUAGES),
                "language_modes": list(_GPT_SOVITS_LANGUAGE_MODES),
                "language_aliases": list(_GPT_SOVITS_LANGUAGE_ALIASES),
                "default_language": "auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    def local_path(model_id: str) -> Path | None:
        if model_id != DEFAULT_MODEL:
            return None
        pretrained = root / "pretrained"
        return pretrained if pretrained.is_dir() and any(pretrained.iterdir()) else None

    return {
        ("tts", "gpt-sovits"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=local_path,
            cache_kinds=("huggingface", "modelscope", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL",
    "MODEL_FAMILIES",
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
