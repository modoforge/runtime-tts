"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "iic/CosyVoice2-0.5B"
MODEL_FAMILY_INSTRUCT2 = "cosyvoice.instruct2"
MODEL_FAMILY_SFT = "cosyvoice.sft"
MODEL_FAMILY_CROSS_LINGUAL = "cosyvoice.cross_lingual"
MODEL_FAMILY_INSTRUCT = "cosyvoice.instruct"
MODEL_FAMILIES = (
    MODEL_FAMILY_INSTRUCT2, MODEL_FAMILY_SFT,
    MODEL_FAMILY_CROSS_LINGUAL, MODEL_FAMILY_INSTRUCT,
)

# Provider-level capability list — union of every supported model.
TTS_CAPABILITIES: list[str] = [
    "reference_zero_shot",
    "preset_voice",
    "voice_design",
    "style_control",
    "generation_control",
    "streaming_generation",
]

# Per-model capability arrays differ:
#   * zero-shot/instruct2/streaming checkpoints (CosyVoice2.x, FunAudioLLM)
#   * SFT-only checkpoint (CosyVoice-300M-SFT)
#   * cross-lingual checkpoint (CosyVoice-300M)
#   * Instruct1 checkpoint (CosyVoice-300M-Instruct)
_CAPS_ZERO_SHOT: list[str] = [
    "reference_zero_shot", "voice_design", "style_control",
    "streaming_generation", "generation_control",
]
_CAPS_SFT: list[str] = [
    "preset_voice", "style_control", "generation_control",
]
_CAPS_CROSS_LINGUAL: list[str] = [
    "reference_zero_shot", "style_control",
    "streaming_generation", "generation_control",
]
_CAPS_INSTRUCT: list[str] = [
    "preset_voice", "voice_design", "style_control", "generation_control",
]

_SFT_PRESET_VOICES: list[str] = [
    "中文女", "中文男", "日语男", "粤语女", "英文女", "英文男", "韩语女",
]

_COSYVOICE_COMMON_LANGUAGES: list[str] = [
    "zh", "en", "ja", "ko", "de", "es", "fr", "it", "ru",
]
_COSYVOICE_SFT_LANGUAGES: list[str] = ["zh", "en", "ja", "ko", "yue"]
_COSYVOICE_CHINESE_DIALECTS: list[str] = [
    "yue", "nan", "sc", "dongbei", "shan3xi", "shan1xi", "wuu",
    "tianjin", "shandong", "ningxia", "gansu",
]
_SFT_PRESET_VOICE_DETAILS: list[dict[str, Any]] = [
    {
        "speaker": "中文女",
        "description": "Clear female Mandarin preset with a balanced, natural tone.",
        "native_language": "Chinese",
        "gender": "female",
        "recommended_scenarios": ["Mandarin narration", "education", "assistant"],
    },
    {
        "speaker": "中文男",
        "description": "Steady male Mandarin preset with a clean midrange.",
        "native_language": "Chinese",
        "gender": "male",
        "recommended_scenarios": ["news reading", "documentary", "dialogue"],
    },
    {
        "speaker": "日语男",
        "description": "Natural Japanese male preset with calm delivery.",
        "native_language": "Japanese",
        "gender": "male",
        "recommended_scenarios": ["Japanese localisation", "tutorial", "dialogue"],
    },
    {
        "speaker": "粤语女",
        "description": "Female Cantonese preset suitable for Cantonese text.",
        "native_language": "Chinese (Cantonese)",
        "gender": "female",
        "recommended_scenarios": ["Cantonese localisation", "regional dialogue"],
    },
    {
        "speaker": "英文女",
        "description": "Bright female English preset with a neutral presentation style.",
        "native_language": "English",
        "gender": "female",
        "recommended_scenarios": ["English narration", "product demo", "e-learning"],
    },
    {
        "speaker": "英文男",
        "description": "Clear male English preset with a direct, informative tone.",
        "native_language": "English",
        "gender": "male",
        "recommended_scenarios": ["explainer", "training", "corporate narration"],
    },
    {
        "speaker": "韩语女",
        "description": "Warm female Korean preset with smooth phrasing.",
        "native_language": "Korean",
        "gender": "female",
        "recommended_scenarios": ["Korean localisation", "drama dialogue", "assistant"],
    },
]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "cosyvoice",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 24000,
        "clone_modes": ["reference-zero-shot"],
        "design_modes": [],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "iic/CosyVoice2-0.5B",
                "model_family": MODEL_FAMILY_INSTRUCT2,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://www.modelscope.cn/models/iic/CosyVoice2-0.5B",
                "risk_level": "high",
                "risk_notes": [
                    "zero_shot_voice_cloning",
                    "cross_lingual_impersonation",
                    "reference_audio_privacy",
                    "instruct_style_control",
                ],
                "capabilities": [
                    "tts", "zero_shot", "cross_lingual", "instruct2", "streaming",
                ],
                "tts_capabilities": list(_CAPS_ZERO_SHOT),
                "supported_languages": list(_COSYVOICE_COMMON_LANGUAGES),
                "supported_chinese_dialects": list(_COSYVOICE_CHINESE_DIALECTS),
                "default_language": "auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "iic/CosyVoice-300M-SFT",
                "model_family": MODEL_FAMILY_SFT,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://www.modelscope.cn/models/iic/CosyVoice-300M-SFT",
                "risk_level": "medium",
                "risk_notes": [
                    "preset_voice_identity",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "sft_voice"],
                "tts_capabilities": list(_CAPS_SFT),
                "supported_languages": list(_COSYVOICE_SFT_LANGUAGES),
                "default_language": "auto",
                "preset_voices": list(_SFT_PRESET_VOICES),
                "preset_voice_details": list(_SFT_PRESET_VOICE_DETAILS),
            },
            {
                "id": "iic/CosyVoice-300M",
                "model_family": MODEL_FAMILY_CROSS_LINGUAL,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://www.modelscope.cn/models/iic/CosyVoice-300M",
                "risk_level": "high",
                "risk_notes": [
                    "zero_shot_voice_cloning",
                    "voice_conversion",
                    "cross_lingual_impersonation",
                    "reference_audio_privacy",
                ],
                "capabilities": [
                    "tts", "zero_shot", "cross_lingual", "voice_convert", "streaming",
                ],
                "tts_capabilities": list(_CAPS_CROSS_LINGUAL),
                "supported_languages": list(_COSYVOICE_SFT_LANGUAGES),
                "default_language": "auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "iic/CosyVoice-300M-Instruct",
                "model_family": MODEL_FAMILY_INSTRUCT,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://www.modelscope.cn/models/iic/CosyVoice-300M-Instruct",
                "risk_level": "medium",
                "risk_notes": [
                    "preset_voice_identity",
                    "instruction_style_control",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": ["tts", "sft_voice", "instruct"],
                "tts_capabilities": list(_CAPS_INSTRUCT),
                "supported_languages": list(_COSYVOICE_SFT_LANGUAGES),
                "default_language": "auto",
                "preset_voices": list(_SFT_PRESET_VOICES),
                "preset_voice_details": list(_SFT_PRESET_VOICE_DETAILS),
            },
            {
                "id": "FunAudioLLM/CosyVoice2-0.5B",
                "model_family": MODEL_FAMILY_INSTRUCT2,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B",
                "risk_level": "high",
                "risk_notes": [
                    "zero_shot_voice_cloning",
                    "cross_lingual_impersonation",
                    "reference_audio_privacy",
                    "instruct_style_control",
                ],
                "capabilities": [
                    "tts", "zero_shot", "cross_lingual", "instruct2", "streaming",
                ],
                "tts_capabilities": list(_CAPS_ZERO_SHOT),
                "supported_languages": list(_COSYVOICE_COMMON_LANGUAGES),
                "supported_chinese_dialects": list(_COSYVOICE_CHINESE_DIALECTS),
                "default_language": "auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
            {
                "id": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
                "model_family": MODEL_FAMILY_INSTRUCT2,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
                "risk_level": "high",
                "risk_notes": [
                    "zero_shot_voice_cloning",
                    "cross_lingual_impersonation",
                    "reference_audio_privacy",
                    "instruct_style_control",
                ],
                "capabilities": [
                    "tts", "zero_shot", "cross_lingual", "instruct2", "streaming",
                ],
                "tts_capabilities": list(_CAPS_ZERO_SHOT),
                "supported_languages": list(_COSYVOICE_COMMON_LANGUAGES),
                "supported_chinese_dialects": list(_COSYVOICE_CHINESE_DIALECTS),
                "default_language": "auto",
                "preset_voices": [],
                "preset_voice_details": [],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("tts", "cosyvoice"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: root / "cosyvoice" / Path(model_id).name,
            cache_kinds=("modelscope", "torch"),
        )
    }


__all__ = [
    "DEFAULT_MODEL", "MODEL_FAMILIES", "MODEL_FAMILY_CROSS_LINGUAL",
    "MODEL_FAMILY_INSTRUCT", "MODEL_FAMILY_INSTRUCT2", "MODEL_FAMILY_SFT",
    "PROVIDERS", "TTS_CAPABILITIES", "model_scan_rules",
]
