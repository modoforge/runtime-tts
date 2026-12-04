"""Static manifest for the local Qwen3-TTS runtime.

``PROVIDERS`` defines static provider metadata. Parameter and command
declarations live in :mod:`modoforge_tts_qwen_runtime.param` and are assembled
by :mod:`modoforge_tts_qwen_runtime.runtime`.

The runtime ships three flavours of checkpoints (CustomVoice, Base,
VoiceDesign) — per-model ``tts_capabilities`` reflect which voice
sources each one accepts at synth time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


# These names are part of the runtime's public surface (the provider and
# command modules import them). Re-exported via this module so callers do
# not need to know about the registry.
__all__ = [
    "DEFAULT_BASE_MODEL",
    "DEFAULT_CUSTOM_VOICE_MODEL",
    "DEFAULT_VOICE",
    "DEFAULT_VOICE_DESIGN_MODEL",
    "MODEL_FAMILIES",
    "MODEL_FAMILY_BASE",
    "MODEL_FAMILY_CUSTOM_VOICE",
    "MODEL_FAMILY_VOICE_DESIGN",
    "SUPPORTED_LANGUAGES",
    "CUSTOM_VOICE_SPEAKERS",
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]


DEFAULT_CUSTOM_VOICE_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
DEFAULT_VOICE_DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign"
DEFAULT_VOICE = "Vivian"
MODEL_FAMILY_CUSTOM_VOICE = "qwen.custom_voice"
MODEL_FAMILY_BASE = "qwen.base"
MODEL_FAMILY_VOICE_DESIGN = "qwen.voice_design"
MODEL_FAMILIES = (
    MODEL_FAMILY_CUSTOM_VOICE, MODEL_FAMILY_BASE, MODEL_FAMILY_VOICE_DESIGN,
)


SUPPORTED_LANGUAGES: list[str] = [
    "Auto", "Chinese", "English", "Japanese", "Korean", "German", "French",
    "Russian", "Portuguese", "Spanish", "Italian",
]


CUSTOM_VOICE_SPEAKERS: list[dict[str, Any]] = [
    {"speaker": "Vivian",
     "description": "Bright, slightly edgy young female voice.",
     "native_language": "Chinese",
     "gender": "female",
     "recommended_scenarios": [
         "youthful narration", "short-form video", "energetic dialogue",
     ]},
    {"speaker": "Serena",
     "description": "Warm, gentle young female voice.",
     "native_language": "Chinese",
     "gender": "female",
     "recommended_scenarios": [
         "audiobook narration", "education", "customer-facing assistant",
     ]},
    {"speaker": "Uncle_Fu",
     "description": "Seasoned male voice with a low, mellow timbre.",
     "native_language": "Chinese",
     "gender": "male",
     "recommended_scenarios": [
         "documentary", "historical narration", "authoritative commentary",
     ]},
    {"speaker": "Dylan",
     "description": "Youthful Beijing male voice with a clear, natural timbre.",
     "native_language": "Chinese (Beijing Dialect)",
     "gender": "male",
     "recommended_scenarios": [
         "localised dialogue", "urban lifestyle content", "casual narration",
     ]},
    {"speaker": "Eric",
     "description": "Lively Chengdu male voice with a slightly husky brightness.",
     "native_language": "Chinese (Sichuan Dialect)",
     "gender": "male",
     "recommended_scenarios": [
         "regional dialogue", "comedy", "character voice-over",
     ]},
    {"speaker": "Ryan",
     "description": "Dynamic male voice with strong rhythmic drive.",
     "native_language": "English",
     "gender": "male",
     "recommended_scenarios": [
         "sports commentary", "trailers", "high-energy narration",
     ]},
    {"speaker": "Aiden",
     "description": "Sunny American male voice with a clear midrange.",
     "native_language": "English",
     "gender": "male",
     "recommended_scenarios": [
         "product demo", "podcast intro", "friendly assistant",
     ]},
    {"speaker": "Ono_Anna",
     "description": "Playful Japanese female voice with a light, nimble timbre.",
     "native_language": "Japanese",
     "gender": "female",
     "recommended_scenarios": [
         "anime-style dialogue", "games", "light entertainment",
     ]},
    {"speaker": "Sohee",
     "description": "Warm Korean female voice with rich emotion.",
     "native_language": "Korean",
     "gender": "female",
     "recommended_scenarios": [
         "drama dialogue", "emotional narration", "Korean localisation",
     ]},
]


_PRESET_VOICES: list[str] = [item["speaker"] for item in CUSTOM_VOICE_SPEAKERS]


# Aggregated runtime-level capability set (union of all model variants).
TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "frozen_voice",
    "preset_voice",
    "voice_design",
    "generation_control",
]


_CAPS_CUSTOM_VOICE: list[str] = ["preset_voice", "voice_design", "generation_control"]
_CAPS_BASE: list[str] = ["reference_zero_shot", "frozen_voice", "generation_control"]
_CAPS_VOICE_DESIGN: list[str] = ["voice_design", "generation_control"]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "qwen",
        "kind": "tts",
        "default_model": DEFAULT_CUSTOM_VOICE_MODEL,
        "default_sample_rate": 24000,
        "clone_modes": ["freeze-file"],
        "design_modes": ["instruction-zero-shot"],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "default_voice": DEFAULT_VOICE,
        "supported_models": (
            {
                "id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                "model_family": MODEL_FAMILY_CUSTOM_VOICE,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                "risk_level": "medium",
                "risk_notes": [
                    "preset_voice_identity",
                    "instruction_style_control",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "custom_voice", "instructions",
                                 "streaming_model"],
                "tts_capabilities": list(_CAPS_CUSTOM_VOICE),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "default_language": "Auto",
                "preset_voices": list(_PRESET_VOICES),
                "preset_voice_details": list(CUSTOM_VOICE_SPEAKERS),
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                "model_family": MODEL_FAMILY_CUSTOM_VOICE,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                "risk_level": "medium",
                "risk_notes": [
                    "preset_voice_identity",
                    "instruction_style_control",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "custom_voice", "instructions",
                                 "streaming_model"],
                "tts_capabilities": list(_CAPS_CUSTOM_VOICE),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "default_language": "Auto",
                "preset_voices": list(_PRESET_VOICES),
                "preset_voice_details": list(CUSTOM_VOICE_SPEAKERS),
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                "model_family": MODEL_FAMILY_BASE,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "voice_impersonation",
                    "reference_audio_privacy",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "voice_clone", "streaming_model"],
                "tts_capabilities": list(_CAPS_BASE),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "default_language": "Auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                "model_family": MODEL_FAMILY_BASE,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                "risk_level": "high",
                "risk_notes": [
                    "voice_cloning_consent_required",
                    "voice_impersonation",
                    "reference_audio_privacy",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "voice_clone", "streaming_model"],
                "tts_capabilities": list(_CAPS_BASE),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "default_language": "Auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
                "model_family": MODEL_FAMILY_VOICE_DESIGN,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
                "risk_level": "medium",
                "risk_notes": [
                    "description_based_voice_design",
                    "instruction_style_control",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "voice_design", "instructions",
                                 "streaming_model"],
                "tts_capabilities": list(_CAPS_VOICE_DESIGN),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "default_language": "Auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                "model_family": MODEL_FAMILY_VOICE_DESIGN,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                "risk_level": "medium",
                "risk_notes": [
                    "description_based_voice_design",
                    "instruction_style_control",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "voice_design", "instructions",
                                 "streaming_model"],
                "tts_capabilities": list(_CAPS_VOICE_DESIGN),
                "supported_languages": list(SUPPORTED_LANGUAGES),
                "default_language": "Auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    """Create provider scan rules from the runtime-registered model root."""
    return {
        ("tts", "qwen"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: root / model_id.replace("/", "--"),
            cache_kinds=("huggingface", "torch"),
        )
    }
