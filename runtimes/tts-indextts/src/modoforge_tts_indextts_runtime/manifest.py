"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "IndexTeam/IndexTTS-1.5"
MODEL_FAMILY_V1 = "indextts.v1"
MODEL_FAMILY_V2 = "indextts.v2"
MODEL_FAMILIES: tuple[str, ...] = (MODEL_FAMILY_V1, MODEL_FAMILY_V2)

TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "emotion",
    "generation_control",
    "audio_boundary_control",
    "provider_other",
]

# IndexTTS-1.5 ships only the legacy ``IndexTTS`` engine which lacks
# emotion conditioning hooks; the audio_boundary_control knobs are also
# IndexTTS-2 only.
_PER_MODEL_CAPS_V1: list[str] = [
    "reference_zero_shot",
    "generation_control",
    "provider_other",
]

_PER_MODEL_CAPS_V2: list[str] = [
    "reference_zero_shot",
    "emotion",
    "generation_control",
    "audio_boundary_control",
    "provider_other",
]

_INDEXTTS_V1_LANGUAGES: list[str] = ["zh"]
_INDEXTTS_V2_LANGUAGES: list[str] = ["zh", "en"]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "indextts",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 24000,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": [],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "IndexTeam/IndexTTS-1.5",
                "model_family": MODEL_FAMILY_V1,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/IndexTeam/IndexTTS-1.5",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "zh_voice_identity_similarity",
                    "reference_audio_privacy",
                ],
                "capabilities": [
                    "tts", "voice_clone", "zero_shot", "cpu_fallback",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS_V1),
                "supported_languages": list(_INDEXTTS_V1_LANGUAGES),
                "default_language": "zh",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "IndexTeam/IndexTTS-2",
                "model_family": MODEL_FAMILY_V2,
                "status": "validated",
                "license": "restricted",
                "source": "https://huggingface.co/IndexTeam/IndexTTS-2/blob/main/LICENSE.txt",
                "risk_level": "high",
                "risk_notes": [
                    "restricted_license_commercial_review_required",
                    "voice_cloning_consent_required",
                    "emotion_control",
                    "duration_control",
                    "downstream_distribution_obligations",
                ],
                "capabilities": [
                    "tts", "voice_clone", "zero_shot", "emotion_control",
                    "duration_control", "cpu_fallback",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS_V2),
                "supported_languages": list(_INDEXTTS_V2_LANGUAGES),
                "default_language": "zh",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("tts", "indextts"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: (
                root / Path(model_id).name.replace("/", "_")
            ),
            cache_kinds=("modelscope", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL",
    "MODEL_FAMILIES",
    "MODEL_FAMILY_V1",
    "MODEL_FAMILY_V2",
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
