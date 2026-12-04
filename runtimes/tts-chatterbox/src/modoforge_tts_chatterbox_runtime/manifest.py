"""Static provider and model declarations for the Chatterbox runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "ResembleAI/chatterbox"
MODEL_FAMILY_CLASSIC = "chatterbox.classic"
MODEL_FAMILY_MULTILINGUAL = "chatterbox.multilingual"
MODEL_FAMILY_TURBO = "chatterbox.turbo"
MODEL_FAMILIES = (
    MODEL_FAMILY_CLASSIC, MODEL_FAMILY_MULTILINGUAL, MODEL_FAMILY_TURBO,
)

LANGUAGE_CHOICES = (
    "ar", "da", "de", "el", "en", "es", "fi", "fr",
    "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
    "pl", "pt", "ru", "sv", "sw", "tr", "zh",
)
ENGLISH_LANGUAGES = ("en",)

TTS_CAPABILITIES = (
    "reference_zero_shot", "emotion", "style_control", "generation_control",
)
CAPABILITIES_CLASSIC = (
    "reference_zero_shot", "emotion", "generation_control",
)
CAPABILITIES_MULTILINGUAL = (
    "reference_zero_shot", "emotion", "generation_control",
)
CAPABILITIES_TURBO = (
    "reference_zero_shot", "generation_control", "style_control",
)

PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "chatterbox",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 24000,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": [],
        "tts_capabilities": list(TTS_CAPABILITIES),
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "ResembleAI/chatterbox",
                "model_family": MODEL_FAMILY_CLASSIC,
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/ResembleAI/chatterbox",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "emotion_exaggeration_control",
                    "reference_audio_privacy",
                ],
                "capabilities": ["tts", "voice_cloning", "emotion"],
                "tts_capabilities": list(CAPABILITIES_CLASSIC),
                "supported_languages": list(ENGLISH_LANGUAGES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "ResembleAI/chatterbox-multilingual",
                "model_family": MODEL_FAMILY_MULTILINGUAL,
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/ResembleAI/chatterbox-multilingual",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "emotion_exaggeration_control",
                    "multilingual_impersonation",
                    "reference_audio_privacy",
                ],
                "capabilities": [
                    "tts", "voice_cloning", "emotion", "multilingual",
                ],
                "tts_capabilities": list(CAPABILITIES_MULTILINGUAL),
                "supported_languages": list(LANGUAGE_CHOICES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "ResembleAI/chatterbox-turbo",
                "model_family": MODEL_FAMILY_TURBO,
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/ResembleAI/chatterbox-turbo",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "low_latency_abuse_surface",
                    "reference_audio_privacy",
                ],
                "capabilities": [
                    "tts", "voice_cloning", "emotion", "low_latency",
                ],
                "tts_capabilities": list(CAPABILITIES_TURBO),
                "supported_languages": list(ENGLISH_LANGUAGES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)

def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    """Create Chatterbox model scan rules for the registered model root."""
    return {
        ("tts", "chatterbox"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: root / Path(model_id).name,
            cache_kinds=("huggingface", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL",
    "LANGUAGE_CHOICES",
    "MODEL_FAMILIES",
    "MODEL_FAMILY_CLASSIC",
    "MODEL_FAMILY_MULTILINGUAL",
    "MODEL_FAMILY_TURBO",
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
