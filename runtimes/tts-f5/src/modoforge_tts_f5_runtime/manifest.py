"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "F5TTS_v1_Base"
MODEL_FAMILIES: tuple[str, ...] = ()

# Hard-coded capability list shared by the runtime-level and per-model
# manifests.
TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "style_control",
    "generation_control",
    "audio_boundary_control",
]

_F5_SUPPORTED_LANGUAGES: list[str] = ["en", "zh"]
_F5_LANGUAGE_NOTES = (
    "Default checkpoints are Emilia ZH-EN based. Cross-lingual generation can "
    "work with reference conditioning or custom fine-tunes; upstream F5-TTS "
    "does not expose a language argument for inference."
)


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "f5-tts",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 24000,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": [],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "F5TTS_v1_Base",
                "status": "validated",
                "license": "CC-BY-NC-4.0",
                "source": "https://huggingface.co/SWivid/F5-TTS",
                "risk_level": "high",
                "risk_notes": [
                    "non_commercial_license",
                    "voice_cloning_consent_required",
                    "cross_lingual_clone",
                    "reference_audio_privacy",
                ],
                "capabilities": ["tts", "voice_cloning", "cross_lingual_clone"],
                "tts_capabilities": TTS_CAPABILITIES,
                "supported_languages": list(_F5_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "language_support_notes": _F5_LANGUAGE_NOTES,
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "F5TTS_Base",
                "status": "validated",
                "license": "CC-BY-NC-4.0",
                "source": "https://huggingface.co/SWivid/F5-TTS",
                "risk_level": "high",
                "risk_notes": [
                    "non_commercial_license",
                    "voice_cloning_consent_required",
                    "reference_audio_privacy",
                ],
                "capabilities": ["tts", "voice_cloning"],
                "tts_capabilities": TTS_CAPABILITIES,
                "supported_languages": list(_F5_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "language_support_notes": _F5_LANGUAGE_NOTES,
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "E2TTS_Base",
                "status": "validated",
                "license": "CC-BY-NC-4.0",
                "source": "https://huggingface.co/SWivid/F5-TTS",
                "risk_level": "high",
                "risk_notes": [
                    "non_commercial_license",
                    "voice_cloning_consent_required",
                    "reference_audio_privacy",
                ],
                "capabilities": ["tts", "voice_cloning"],
                "tts_capabilities": TTS_CAPABILITIES,
                "supported_languages": list(_F5_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "language_support_notes": _F5_LANGUAGE_NOTES,
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("tts", "f5-tts"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: root / model_id,
            cache_kinds=("huggingface", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL", "MODEL_FAMILIES", "PROVIDERS", "TTS_CAPABILITIES",
    "model_scan_rules",
]
