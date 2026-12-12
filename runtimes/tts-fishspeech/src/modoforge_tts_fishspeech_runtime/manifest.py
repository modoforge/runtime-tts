"""Static provider and model-scan declarations for Fish Speech 3.0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "fishaudio/s2-pro"
MODEL_FAMILY_S2 = "fishspeech.s2"
MODEL_FAMILY_DRAMA3 = "fishspeech.drama3"
MODEL_FAMILIES: tuple[str, ...] = (MODEL_FAMILY_S2, MODEL_FAMILY_DRAMA3)

TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "style_control",
    "generation_control",
]

_PER_MODEL_CAPS: list[str] = [
    "reference_zero_shot",
    "style_control",
    "generation_control",
]

_FISHSPEECH_SUPPORTED_LANGUAGES: list[str] = [
    "en", "zh", "ja", "de", "fr", "es", "ko", "ar", "ru", "nl", "it",
    "pl", "pt",
]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "fishspeech",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 44100,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": [],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "fishaudio/s2-pro",
                "model_family": MODEL_FAMILY_S2,
                "status": "validated",
                "license": "Fish-Audio-Research-License",
                "source": "https://huggingface.co/fishaudio/s2-pro",
                "risk_level": "high",
                "risk_notes": [
                    "research_license_commercial_review_required",
                    "voice_cloning_consent_required",
                    "reference_voice_library_governance",
                    "dmca_and_local_law_conditions",
                ],
                "capabilities": [
                    "tts", "voice_cloning", "multilingual", "multi_speaker",
                    "inline_instructions", "reference_voice_library",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS),
                "supported_languages": list(_FISHSPEECH_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "fishaudio/drama-3",
                "model_family": MODEL_FAMILY_DRAMA3,
                "status": "validated",
                "license": "Fish-Audio-Community-License-1.0",
                "source": "https://huggingface.co/fishaudio/drama-3",
                "risk_level": "high",
                "risk_notes": [
                    "community_license_revenue_threshold_and_no_hosted_service",
                    "voice_cloning_consent_required",
                    "reference_voice_library_governance",
                    "dmca_and_local_law_conditions",
                ],
                "capabilities": [
                    "tts", "voice_cloning", "multilingual", "multi_speaker",
                    "inline_instructions", "long_form", "local_editing",
                    "reference_voice_library",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS),
                "supported_languages": list(_FISHSPEECH_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("tts", "fishspeech"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: root / Path(model_id).name.replace("/", "_"),
            cache_kinds=("huggingface", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL",
    "MODEL_FAMILIES",
    "MODEL_FAMILY_DRAMA3",
    "MODEL_FAMILY_S2",
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
