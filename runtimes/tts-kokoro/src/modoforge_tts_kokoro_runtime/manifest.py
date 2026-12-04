"""Static provider and model-scan declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_MODEL = "hexgrad/Kokoro-82M"
MODEL_FAMILY_82M = "kokoro.82m"
MODEL_FAMILIES: tuple[str, ...] = (MODEL_FAMILY_82M,)

TTS_CAPABILITIES: list[str] = [
    "frozen_voice",
    "preset_voice",
    "voice_blend",
    "style_control",
    "audio_boundary_control",
]

_PER_MODEL_CAPS: list[str] = [
    "preset_voice",
    "frozen_voice",
    "voice_blend",
    "style_control",
    "audio_boundary_control",
]


_KOKORO_82M_PRESET_VOICES: list[str] = [
    "af_heart",
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "jf_alpha",
    "jf_gongitsune",
    "jf_nezumi",
    "jf_tebukuro",
    "jm_kumo",
    "zf_xiaobei",
    "zf_xiaoni",
    "zf_xiaoxiao",
    "zf_xiaoyi",
    "zm_yunjian",
    "zm_yunxi",
    "zm_yunxia",
    "zm_yunyang",
    "ef_dora",
    "em_alex",
    "em_santa",
    "ff_siwis",
    "hf_alpha",
    "hf_beta",
    "hm_omega",
    "hm_psi",
    "if_sara",
    "im_nicola",
    "pf_dora",
    "pm_alex",
    "pm_santa",
]

_KOKORO_82M_V11_ZH_PRESET_VOICES: list[str] = [
    "af_maple", "af_sol", "bf_vale",
    "zf_001", "zf_002", "zf_003", "zf_004", "zf_005", "zf_006", "zf_007",
    "zf_008", "zf_017", "zf_018", "zf_019", "zf_021", "zf_022", "zf_023",
    "zf_024", "zf_026", "zf_027", "zf_028", "zf_032", "zf_036", "zf_038",
    "zf_039", "zf_040", "zf_042", "zf_043", "zf_044", "zf_046", "zf_047",
    "zf_048", "zf_049", "zf_051", "zf_059", "zf_060", "zf_067", "zf_070",
    "zf_071", "zf_072", "zf_073", "zf_074", "zf_075", "zf_076", "zf_077",
    "zf_078", "zf_079", "zf_083", "zf_084", "zf_085", "zf_086", "zf_087",
    "zf_088", "zf_090", "zf_092", "zf_093", "zf_094", "zf_099",
    "zm_009", "zm_010", "zm_011", "zm_012", "zm_013", "zm_014", "zm_015",
    "zm_016", "zm_020", "zm_025", "zm_029", "zm_030", "zm_031", "zm_033",
    "zm_034", "zm_035", "zm_037", "zm_041", "zm_045", "zm_050", "zm_052",
    "zm_053", "zm_054", "zm_055", "zm_056", "zm_057", "zm_058", "zm_061",
    "zm_062", "zm_063", "zm_064", "zm_065", "zm_066", "zm_068", "zm_069",
    "zm_080", "zm_081", "zm_082", "zm_089", "zm_091", "zm_095", "zm_096",
    "zm_097", "zm_098", "zm_100",
]

_KOKORO_82M_LANGUAGES: list[str] = [
    "en-us", "en-gb", "ja", "cmn", "zh", "es", "fr-fr", "hi", "it", "pt-br",
]
_KOKORO_82M_V11_ZH_LANGUAGES: list[str] = ["cmn", "zh", "en-us", "en-gb"]

_KOKORO_82M_PRESET_VOICE_DETAILS: list[dict[str, Any]] = [
    {
        "speaker": "af_bella",
        "description": "Expressive American English female voice with a bright tone.",
        "native_language": "English (American)",
        "gender": "female",
        "recommended_scenarios": ["audiobook", "character dialogue", "marketing"],
    },
    {
        "speaker": "af_nicole",
        "description": "American English female voice with a clear, intimate delivery.",
        "native_language": "English (American)",
        "gender": "female",
        "recommended_scenarios": ["podcast", "storytelling", "assistant"],
    },
    {
        "speaker": "af_sarah",
        "description": "Balanced American English female voice for general narration.",
        "native_language": "English (American)",
        "gender": "female",
        "recommended_scenarios": ["training", "explainer", "subtitle preview"],
    },
    {
        "speaker": "af_sky",
        "description": "Light American English female voice with a youthful feel.",
        "native_language": "English (American)",
        "gender": "female",
        "recommended_scenarios": ["short video", "casual narration"],
    },
    {
        "speaker": "am_adam",
        "description": "American English male voice with a low, grounded timbre.",
        "native_language": "English (American)",
        "gender": "male",
        "recommended_scenarios": ["documentary", "announcer", "technical narration"],
    },
    {
        "speaker": "am_michael",
        "description": "American English male voice with a natural midrange.",
        "native_language": "English (American)",
        "gender": "male",
        "recommended_scenarios": ["tutorial", "news reading", "assistant"],
    },
    {
        "speaker": "bf_emma",
        "description": "British English female voice with a polished presentation tone.",
        "native_language": "English (British)",
        "gender": "female",
        "recommended_scenarios": ["formal narration", "documentary", "education"],
    },
    {
        "speaker": "bf_isabella",
        "description": "British English female voice with a soft, refined character.",
        "native_language": "English (British)",
        "gender": "female",
        "recommended_scenarios": ["audiobook", "luxury brand", "calm narration"],
    },
    {
        "speaker": "bm_george",
        "description": "British English male voice with a mature, steady timbre.",
        "native_language": "English (British)",
        "gender": "male",
        "recommended_scenarios": ["documentary", "history", "formal narration"],
    },
    {
        "speaker": "bm_lewis",
        "description": "British English male voice with a clear, conversational style.",
        "native_language": "English (British)",
        "gender": "male",
        "recommended_scenarios": ["training", "dialogue", "explainer"],
    },
]

_KOKORO_82M_PRESET_VOICE_DETAIL_OVERRIDES: dict[str, dict[str, Any]] = {
    item["speaker"]: item for item in _KOKORO_82M_PRESET_VOICE_DETAILS
}

_KOKORO_V10_LANGUAGE_BY_PREFIX: dict[str, str] = {
    "a": "English (American)",
    "b": "English (British)",
    "j": "Japanese",
    "z": "Chinese (Mandarin)",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "p": "Portuguese (Brazilian)",
}

_KOKORO_V10_LANGUAGE_LABEL_BY_PREFIX: dict[str, str] = {
    "a": "American English",
    "b": "British English",
    "j": "Japanese",
    "z": "Mandarin Chinese",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "p": "Brazilian Portuguese",
}

_KOKORO_V10_VOICE_STATS: dict[str, dict[str, str | None]] = {
    "af_heart": {"quality": None, "training": None, "grade": "A"},
    "af_alloy": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "af_aoede": {"quality": "B", "training": "H hours", "grade": "C+"},
    "af_bella": {"quality": "A", "training": "HH hours", "grade": "A-"},
    "af_jessica": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "af_kore": {"quality": "B", "training": "H hours", "grade": "C+"},
    "af_nicole": {"quality": "B", "training": "HH hours", "grade": "B-"},
    "af_nova": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "af_river": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "af_sarah": {"quality": "B", "training": "H hours", "grade": "C+"},
    "af_sky": {"quality": "B", "training": "M minutes", "grade": "C-"},
    "am_adam": {"quality": "D", "training": "H hours", "grade": "F+"},
    "am_echo": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "am_eric": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "am_fenrir": {"quality": "B", "training": "H hours", "grade": "C+"},
    "am_liam": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "am_michael": {"quality": "B", "training": "H hours", "grade": "C+"},
    "am_onyx": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "am_puck": {"quality": "B", "training": "H hours", "grade": "C+"},
    "am_santa": {"quality": "C", "training": "M minutes", "grade": "D-"},
    "bf_alice": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "bf_emma": {"quality": "B", "training": "HH hours", "grade": "B-"},
    "bf_isabella": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "bf_lily": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "bm_daniel": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "bm_fable": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "bm_george": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "bm_lewis": {"quality": "C", "training": "H hours", "grade": "D+"},
    "jf_alpha": {"quality": "B", "training": "H hours", "grade": "C+"},
    "jf_gongitsune": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "jf_nezumi": {"quality": "B", "training": "M minutes", "grade": "C-"},
    "jf_tebukuro": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "jm_kumo": {"quality": "B", "training": "M minutes", "grade": "C-"},
    "zf_xiaobei": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zf_xiaoni": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zf_xiaoxiao": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zf_xiaoyi": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zm_yunjian": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zm_yunxi": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zm_yunxia": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "zm_yunyang": {"quality": "C", "training": "MM minutes", "grade": "D"},
    "ef_dora": {"quality": None, "training": None, "grade": None},
    "em_alex": {"quality": None, "training": None, "grade": None},
    "em_santa": {"quality": None, "training": None, "grade": None},
    "ff_siwis": {"quality": "B", "training": "<11 hours", "grade": "B-"},
    "hf_alpha": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "hf_beta": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "hm_omega": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "hm_psi": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "if_sara": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "im_nicola": {"quality": "B", "training": "MM minutes", "grade": "C"},
    "pf_dora": {"quality": None, "training": None, "grade": None},
    "pm_alex": {"quality": None, "training": None, "grade": None},
    "pm_santa": {"quality": None, "training": None, "grade": None},
}

_KOKORO_VOICE_STYLE_NOTES: dict[str, str] = {
    "af_heart": "flagship warm female preset",
    "af_bella": "expressive, bright female preset",
    "af_nicole": "clear, intimate female preset",
    "bf_emma": "polished British female preset",
    "bf_isabella": "soft, refined British female preset",
    "bm_george": "mature, steady British male preset",
    "bm_lewis": "clear, conversational British male preset",
    "ff_siwis": "single French female preset based on SIWIS data",
}

_KOKORO_SCENARIOS_BY_PREFIX: dict[str, list[str]] = {
    "a": ["English narration", "dialogue", "short-form content"],
    "b": ["British narration", "education", "documentary"],
    "j": ["Japanese narration", "character dialogue", "multilingual content"],
    "z": ["Mandarin narration", "Chinese dialogue", "bilingual content"],
    "e": ["Spanish narration", "localized dialogue", "short-form content"],
    "f": ["French narration", "localized dialogue", "education"],
    "h": ["Hindi narration", "localized dialogue", "short-form content"],
    "i": ["Italian narration", "localized dialogue", "short-form content"],
    "p": ["Brazilian Portuguese narration", "localized dialogue", "short-form content"],
}


def _compact_voice_name(speaker: str) -> str:
    name = speaker.split("_", 1)[-1]
    return name.replace("_", " ").title()


def _quality_note(stats: dict[str, str | None]) -> str:
    quality = stats.get("quality")
    training = stats.get("training")
    grade = stats.get("grade")
    parts: list[str] = []
    if quality:
        parts.append(f"target quality {quality}")
    if training:
        parts.append(f"training duration {training}")
    if grade:
        parts.append(f"overall grade {grade}")
    return "; ".join(parts) if parts else "ungraded upstream preset"


def _kokoro_v10_voice_detail(speaker: str) -> dict[str, Any]:
    override = _KOKORO_82M_PRESET_VOICE_DETAIL_OVERRIDES.get(speaker)
    native_language = _KOKORO_V10_LANGUAGE_BY_PREFIX.get(
        speaker[0], "Multilingual",
    )
    language_label = _KOKORO_V10_LANGUAGE_LABEL_BY_PREFIX.get(
        speaker[0], "multilingual",
    )
    gender = "female" if speaker[1:2] == "f" else "male"
    stats = _KOKORO_V10_VOICE_STATS.get(
        speaker, {"quality": None, "training": None, "grade": None},
    )
    style_note = _KOKORO_VOICE_STYLE_NOTES.get(speaker)
    if style_note is None:
        style_note = f"{_compact_voice_name(speaker)} {language_label} {gender} preset"
    scenarios = list(_KOKORO_SCENARIOS_BY_PREFIX.get(
        speaker[0], ["offline narration", "dialogue", "short-form content"],
    ))
    if override is not None:
        scenarios = list(override.get("recommended_scenarios", scenarios))

    return {
        "speaker": speaker,
        "description": (
            f"{style_note} from the Kokoro v1.0 native voice set; "
            f"{_quality_note(stats)}."
        ),
        "native_language": native_language,
        "gender": gender,
        "recommended_scenarios": scenarios,
        "target_quality": stats.get("quality"),
        "training_duration": stats.get("training"),
        "overall_grade": stats.get("grade"),
        "source_notes": "Derived from hexgrad/Kokoro-82M VOICES.md when available.",
    }


_KOKORO_82M_PRESET_VOICE_DETAILS = [
    _kokoro_v10_voice_detail(speaker)
    for speaker in _KOKORO_82M_PRESET_VOICES
]

_KOKORO_V11_NAMED_VOICE_DETAILS: dict[str, dict[str, Any]] = {
    "af_maple": {
        "description": (
            "Maple is an American English female preset from the Kokoro "
            "v1.1-zh native set, useful for English lines inside bilingual work."
        ),
        "native_language": "English (American)",
        "gender": "female",
        "recommended_scenarios": [
            "English narration", "bilingual content", "character dialogue",
        ],
    },
    "af_sol": {
        "description": (
            "Sol is an American English female preset from the Kokoro v1.1-zh "
            "native set, suited to clear English narration and bilingual previews."
        ),
        "native_language": "English (American)",
        "gender": "female",
        "recommended_scenarios": [
            "English narration", "bilingual content", "assistant voice",
        ],
    },
    "bf_vale": {
        "description": (
            "Vale is a mature British English female preset from the Kokoro "
            "v1.1-zh native set."
        ),
        "native_language": "English (British)",
        "gender": "female",
        "recommended_scenarios": [
            "British narration", "mature character", "bilingual content",
        ],
    },
}


def _kokoro_v11_voice_detail(speaker: str) -> dict[str, Any]:
    named = _KOKORO_V11_NAMED_VOICE_DETAILS.get(speaker)
    if named is not None:
        return {
            "speaker": speaker,
            **named,
            "voice_set": "Kokoro-82M-v1.1-zh",
            "source_notes": "Derived from the v1.1-zh native voice asset name.",
        }

    gender = "female" if speaker.startswith("zf_") else "male"
    catalog_number = speaker.split("_", 1)[1]
    return {
        "speaker": speaker,
        "description": (
            f"Mandarin Chinese {gender} numbered preset {catalog_number} "
            "from the Kokoro v1.1-zh native voice set."
        ),
        "native_language": "Chinese (Mandarin)",
        "gender": gender,
        "recommended_scenarios": [
            "Mandarin narration", "Chinese dialogue", "offline preview",
        ],
        "voice_set": "Kokoro-82M-v1.1-zh",
        "catalog_number": catalog_number,
        "source_notes": "Derived from the v1.1-zh native numbered voice asset name.",
    }


_KOKORO_82M_V11_ZH_PRESET_VOICE_DETAILS: list[dict[str, Any]] = [
    _kokoro_v11_voice_detail(speaker)
    for speaker in _KOKORO_82M_V11_ZH_PRESET_VOICES
]


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "kokoro",
        "kind": "tts",
        "default_model": DEFAULT_MODEL,
        "default_sample_rate": 24000,
        "clone_modes": [],
        "design_modes": ["voice", "blend", "freeze-file"],
        "tts_capabilities": TTS_CAPABILITIES,
        "model_families": list(MODEL_FAMILIES),
        "supported_models": (
            {
                "id": "hexgrad/Kokoro-82M",
                "model_family": MODEL_FAMILY_82M,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/hexgrad/Kokoro-82M",
                "risk_level": "low",
                "risk_notes": [
                    "preset_voice_identity",
                    "voice_blend_style_similarity",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": [
                    "tts", "voice_preset", "voice_blend", "cpu_fallback",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS),
                "supported_languages": list(_KOKORO_82M_LANGUAGES),
                "default_language": "en-us",
                "preset_voices": list(_KOKORO_82M_PRESET_VOICES),
                "preset_voice_details": list(_KOKORO_82M_PRESET_VOICE_DETAILS),
            },
            {
                "id": "hexgrad/Kokoro-82M-v1.1-zh",
                "model_family": MODEL_FAMILY_82M,
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh",
                "risk_level": "low",
                "risk_notes": [
                    "preset_voice_identity",
                    "voice_blend_style_similarity",
                    "synthetic_content_disclosure_recommended",
                ],
                "capabilities": [
                    "tts", "voice_preset", "voice_blend", "zh",
                ],
                "tts_capabilities": list(_PER_MODEL_CAPS),
                "supported_languages": list(_KOKORO_82M_V11_ZH_LANGUAGES),
                "default_language": "cmn",
                "preset_voices": list(_KOKORO_82M_V11_ZH_PRESET_VOICES),
                "preset_voice_details": list(_KOKORO_82M_V11_ZH_PRESET_VOICE_DETAILS),
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    def local_path(model_id: str) -> Path | None:
        candidate = root / Path(model_id).name.replace("/", "_")
        voices = (
            _KOKORO_82M_V11_ZH_PRESET_VOICES
            if model_id == "hexgrad/Kokoro-82M-v1.1-zh"
            else _KOKORO_82M_PRESET_VOICES
        )
        required_files = (
            candidate / "model.pth",
            candidate / "config.json",
            *(candidate / "voices" / f"{voice}.pt" for voice in voices),
        )
        if not all(path.is_file() and path.stat().st_size > 0 for path in required_files):
            return None
        return candidate

    return {
        ("tts", "kokoro"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=local_path,
        )
    }


__all__ = [
    "DEFAULT_MODEL",
    "MODEL_FAMILIES",
    "MODEL_FAMILY_82M",
    "PROVIDERS",
    "TTS_CAPABILITIES",
    "model_scan_rules",
]
