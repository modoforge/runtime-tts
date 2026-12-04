"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "fishaudio/openaudio-s1-mini"
MODEL_FAMILIES: tuple[str, ...] = ()

TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "style_control",
    "generation_control",
]

# All currently shipped Fish Speech checkpoints expose the same set of
# upstream knobs; maintain consistency with provider specifications.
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
                "id": "fishaudio/openaudio-s1-mini",
                "status": "validated",
                "license": "CC-BY-NC-SA-4.0",
                "source": "https://huggingface.co/fishaudio/openaudio-s1-mini",
                "risk_level": "high",
                "risk_notes": [
                    "non_commercial_share_alike_license",
                    "voice_cloning_consent_required",
                    "reference_voice_library_governance",
                    "dmca_and_local_law_conditions",
                ],
                "capabilities": [
                    "tts", "voice_cloning", "multilingual",
                    "reference_voice_library",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS),
                "supported_languages": list(_FISHSPEECH_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "fishaudio/fish-speech-1.5",
                "status": "validated",
                "license": "CC-BY-NC-SA-4.0",
                "source": "https://huggingface.co/fishaudio/fish-speech-1.5",
                "risk_level": "high",
                "risk_notes": [
                    "non_commercial_share_alike_license",
                    "voice_cloning_consent_required",
                    "reference_audio_privacy",
                ],
                "capabilities": ["tts", "voice_cloning", "multilingual"],
                "tts_capabilities": list(_PER_MODEL_CAPS),
                "supported_languages": list(_FISHSPEECH_SUPPORTED_LANGUAGES),
                "default_language": "en",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "fishaudio/s1-mini",
                "status": "validated",
                "license": "CC-BY-NC-SA-4.0",
                "source": "https://huggingface.co/fishaudio/s1-mini",
                "risk_level": "high",
                "risk_notes": [
                    "non_commercial_share_alike_license",
                    "voice_cloning_consent_required",
                    "dmca_and_local_law_conditions",
                ],
                "capabilities": ["tts", "voice_cloning", "multilingual"],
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
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
