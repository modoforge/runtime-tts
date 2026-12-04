"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "openbmb/VoxCPM2"
MODEL_FAMILY_V2 = "voxcpm.v2"
MODEL_FAMILY_LEGACY = "voxcpm.legacy"
MODEL_FAMILIES: tuple[str, ...] = (MODEL_FAMILY_V2, MODEL_FAMILY_LEGACY)
SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "Auto", "Arabic", "Burmese", "Chinese", "Danish", "Dutch",
    "English", "Finnish", "French", "German", "Greek", "Hebrew",
    "Hindi", "Indonesian", "Italian", "Japanese", "Khmer", "Korean",
    "Lao", "Malay", "Norwegian", "Polish", "Portuguese", "Russian",
    "Spanish", "Swahili", "Swedish", "Tagalog", "Thai", "Turkish",
    "Vietnamese", "Cantonese", "Sichuanese", "Wu", "Northeastern Mandarin",
    "Henan", "Shaanxi", "Shandong", "Tianjin", "Hokkien",
)


TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "voice_design",
    "style_control",
    "generation_control",
]

_CAPS_VOXCPM2: list[str] = [
    "reference_zero_shot",
    "voice_design",
    "style_control",
    "generation_control",
]
_CAPS_LEGACY: list[str] = [
    "reference_zero_shot",
    "generation_control",
]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "voxcpm",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 48000,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": ["instruction-zero-shot"],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "openbmb/VoxCPM2",
                "model_family": MODEL_FAMILY_V2,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/openbmb/VoxCPM2",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "voice_impersonation",
                    "reference_audio_privacy",
                    "instruction_style_control",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": [
                    "tts", "voice_clone", "voice_design", "instructions",
                    "multilingual", "streaming_model",
                ],
                "tts_capabilities": list(_CAPS_VOXCPM2),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "supported_chinese_dialects": [
                    "Sichuanese", "Cantonese", "Wu", "Northeastern Mandarin",
                    "Henan", "Shaanxi", "Shandong", "Tianjin", "Hokkien",
                ],
                "default_language": "Auto",
                "language_support_notes": (
                    "VoxCPM infers language from raw text; use language as an "
                    "upper-layer hint rather than a model input."
                ),
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "openbmb/VoxCPM1.5",
                "model_family": MODEL_FAMILY_LEGACY,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/openbmb/VoxCPM1.5",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "voice_impersonation",
                    "reference_audio_privacy",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "voice_clone"],
                "tts_capabilities": list(_CAPS_LEGACY),
                "supported_languages": ["Chinese", "English"],
                "default_language": "Auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "openbmb/VoxCPM-0.5B",
                "model_family": MODEL_FAMILY_LEGACY,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/openbmb/VoxCPM-0.5B",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "voice_impersonation",
                    "reference_audio_privacy",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "voice_clone"],
                "tts_capabilities": list(_CAPS_LEGACY),
                "supported_languages": ["Chinese", "English"],
                "default_language": "Auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("tts", "voxcpm"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: root / model_id.replace("/", "--"),
            cache_kinds=("huggingface", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL",
    "MODEL_FAMILIES",
    "MODEL_FAMILY_LEGACY",
    "MODEL_FAMILY_V2",
    "PROVIDERS",
    "SUPPORTED_LANGUAGES",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
