"""Tests for the shared TTS-runtime manifest + model-scan plumbing.

Covers the new ``manifest provider`` / ``models list`` shape via the
pinned ``runtime-common`` package and the per-runtime ``manifest``
modules as a parametrised smoke check.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# ── HuggingFace cache directory layout helper ──────────────────────


def _seed_hf_cache(hub_dir: Path, repo_id: str) -> Path:
    owner, name = repo_id.split("/", 1)
    repo_dir = hub_dir / f"models--{owner}--{name.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / "main"
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "weights.bin").write_bytes(b"x")
    return repo_dir


# ── Tests against the shared scanner / manifest builder ────────────


def test_scan_huggingface_cache_disk_fallback(tmp_path):
    from modoforge_runtime_common import model_scan

    hub = tmp_path / "hub"
    hub.mkdir()
    _seed_hf_cache(hub, "Owner/RepoOne")
    _seed_hf_cache(hub, "Other/RepoTwo")

    found = model_scan._scan_huggingface_via_disk(hub)
    assert "Owner/RepoOne" in found
    assert "Other/RepoTwo" in found


def test_build_models_manifest_validated_and_custom(tmp_path):
    from modoforge_runtime_common.model_scan import (
        ModelScanRule,
        build_models_manifest,
    )

    domain_root = tmp_path / "tts_demo"
    cache_root = domain_root / "_cache"
    hub = cache_root / "huggingface" / "hub"
    hub.mkdir(parents=True)

    # Validated id seeded into HF cache (no explicit model dir).
    _seed_hf_cache(hub, "Demo/Validated")
    # Custom id only present in HF cache.
    _seed_hf_cache(hub, "Demo/Custom")

    rule = ModelScanRule(
        domain_root=domain_root,
        cache_root=cache_root,
        local_path_for=lambda _id: None,
        cache_kinds=("huggingface",),
    )
    providers = (
        {
            "provider": "demo",
            "kind": "tts",
            "default_model": "Demo/Validated",
            "default_sample_rate": 24000,
            "tts_capabilities": [],
            "clone_modes": [],
            "design_modes": [],
            "supported_models": [
                {
                    "id": "Demo/Validated",
                    "status": "supported",
                    "license": "Apache-2.0",
                },
            ],
        },
    )

    payload = build_models_manifest(
        runtime_name="tts-demo",
        providers=providers,
        rules={("tts", "demo"): rule},
        kind="tts",
        provider="demo",
        models_root=tmp_path,
    )
    ids = [m["id"] for m in payload["models"]]
    assert ids == ["Demo/Validated", "Demo/Custom"]

    validated = payload["models"][0]
    assert validated["status"] == "validated"
    assert validated["downloaded"] is True
    assert validated["path"].startswith("tts_demo/_cache/huggingface/hub/")
    assert validated["license"] == "Apache-2.0"

    custom = payload["models"][1]
    assert custom == {
        "id": "Demo/Custom",
        "downloaded": True,
        "path": validated["path"].replace("Validated", "Custom"),
        "source": "https://huggingface.co/Demo/Custom",
    }


def test_build_models_manifest_validated_only_excludes_custom(tmp_path):
    from modoforge_runtime_common.model_scan import (
        ModelScanRule,
        build_models_manifest,
    )

    domain_root = tmp_path / "tts_demo"
    cache_root = domain_root / "_cache"
    hub = cache_root / "huggingface" / "hub"
    hub.mkdir(parents=True)
    _seed_hf_cache(hub, "Demo/Custom")

    rule = ModelScanRule(
        domain_root=domain_root,
        cache_root=cache_root,
        local_path_for=lambda _id: None,
        cache_kinds=("huggingface",),
    )
    providers = (
        {
            "provider": "demo",
            "kind": "tts",
            "default_model": "Demo/Validated",
            "default_sample_rate": 24000,
            "tts_capabilities": [],
            "clone_modes": [],
            "design_modes": [],
            "supported_models": [{"id": "Demo/Validated"}],
        },
    )

    payload = build_models_manifest(
        runtime_name="tts-demo",
        providers=providers,
        rules={("tts", "demo"): rule},
        kind="tts",
        provider="demo",
        include_validated=True,
        include_custom=False,
        models_root=tmp_path,
    )
    assert [m["id"] for m in payload["models"]] == ["Demo/Validated"]
    assert payload["models"][0]["downloaded"] is False
    assert "path" not in payload["models"][0]


def test_build_models_manifest_explicit_dir_overrides_cache(tmp_path):
    from modoforge_runtime_common.model_scan import (
        ModelScanRule,
        build_models_manifest,
    )

    domain_root = tmp_path / "tts_demo"
    cache_root = domain_root / "_cache"
    explicit = domain_root / "Validated"
    explicit.mkdir(parents=True)
    (explicit / "weights.bin").write_bytes(b"x")
    (cache_root / "huggingface" / "hub").mkdir(parents=True)
    _seed_hf_cache(cache_root / "huggingface" / "hub", "Demo/Validated")

    rule = ModelScanRule(
        domain_root=domain_root,
        cache_root=cache_root,
        local_path_for=lambda model_id: explicit,
        cache_kinds=("huggingface",),
    )
    providers = (
        {
            "provider": "demo",
            "kind": "tts",
            "default_model": "Demo/Validated",
            "default_sample_rate": 24000,
            "tts_capabilities": [],
            "clone_modes": [],
            "design_modes": [],
            "supported_models": [{"id": "Demo/Validated"}],
        },
    )

    payload = build_models_manifest(
        runtime_name="tts-demo",
        providers=providers,
        rules={("tts", "demo"): rule},
        kind="tts",
        provider="demo",
        models_root=tmp_path,
    )
    assert payload["models"][0]["path"] == "tts_demo/Validated"


# ── Per-runtime parametrised manifest smoke tests ───────────────────


_RUNTIMES = (
    (
        "tts-chatterbox",
        "modoforge_tts_chatterbox_runtime",
        "chatterbox",
        "tts_chatterbox",
    ),
    ("tts-cosyvoice", "modoforge_tts_cosyvoice_runtime", "cosyvoice", "tts_cosyvoice"),
    ("tts-f5", "modoforge_tts_f5_runtime", "f5-tts", "tts_f5"),
    (
        "tts-fishspeech",
        "modoforge_tts_fishspeech_runtime",
        "fishspeech",
        "tts_fishspeech",
    ),
    (
        "tts-gpt-sovits",
        "modoforge_tts_gpt_sovits_runtime",
        "gpt-sovits",
        "tts_gpt_sovits",
    ),
    ("tts-indextts", "modoforge_tts_indextts_runtime", "indextts", "tts_indextts"),
    ("tts-kokoro", "modoforge_tts_kokoro_runtime", "kokoro", "tts_kokoro"),
    ("tts-qwen", "modoforge_tts_qwen_runtime", "qwen", "tts_qwen"),
    ("tts-voxcpm", "modoforge_tts_voxcpm_runtime", "voxcpm", "tts_voxcpm"),
)


@pytest.fixture(params=_RUNTIMES, ids=[r[0] for r in _RUNTIMES])
def runtime_modules(request, tmp_path, monkeypatch, capsys):
    runtime_dir, module_name, provider_name, domain = request.param
    src = ROOT / "runtimes" / runtime_dir / "src"
    monkeypatch.syspath_prepend(str(src))

    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "."):
            sys.modules.pop(name, None)

    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path))

    pkg = importlib.import_module(module_name)
    cli = importlib.import_module(f"{module_name}.cli")

    def run_json(*argv):
        assert cli.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    return runtime_dir, provider_name, domain, pkg, run_json


def test_runtime_manifest_provider_payload(runtime_modules):
    runtime_dir, provider_name, _domain, _pkg, run_json = runtime_modules
    payload = run_json("manifest", "provider")
    assert payload["runtime"] == runtime_dir
    assert payload["provider"] == provider_name
    assert "supported_models" not in payload
    assert "parameters" not in payload
    assert "parameter_specs" not in payload
    assert isinstance(payload["model_families"], list)


def test_runtime_manifest_provider_payload_can_include_supported_models(
    runtime_modules,
):
    _runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    payload = run_json("manifest", "provider", "--include-supported-models")
    assert payload["supported_models"]


def test_runtime_manifest_install_excludes_parameters(
    runtime_modules,
    tmp_path,
):
    _runtime_dir, _provider_name, _domain, pkg, _run_json = runtime_modules
    cli = importlib.import_module(f"{pkg.__name__}.cli")
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    input_path.write_text('{"profile": "test"}\n', encoding="utf-8")

    assert cli.main(
        [
            "manifest",
            "install",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    ) == 0

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert "parameters" not in payload
    assert "parameter_specs" not in payload
    assert "providers" not in payload


def test_chatterbox_family_manifest_declares_model_metadata(
    runtime_modules,
):
    runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    if runtime_dir != "tts-chatterbox":
        pytest.skip("chatterbox-specific parameter taxonomy")

    payload = run_json("manifest", "provider")
    assert "chatterbox_multilingual" not in payload["tts_capabilities"]
    assert "generation_control_chatterbox_turbo" not in payload["tts_capabilities"]

    models_payload = run_json("models", "list", "--validated")
    model_families = {
        model["id"]: model["model_family"] for model in models_payload["models"]
    }
    assert model_families == {
        "ResembleAI/chatterbox": "chatterbox.classic",
        "ResembleAI/chatterbox-multilingual": "chatterbox.multilingual",
        "ResembleAI/chatterbox-turbo": "chatterbox.turbo",
    }


def test_fishspeech_manifest_omits_pseudo_capability(runtime_modules):
    runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    if runtime_dir != "tts-fishspeech":
        pytest.skip("fishspeech-specific parameter taxonomy")

    payload = run_json("manifest", "provider")
    assert "provider_other" not in payload["tts_capabilities"]
    assert all(
        "provider_other" not in model["tts_capabilities"]
        for model in run_json("models", "list", "--validated")[
            "models"
        ]
    )


def test_runtime_model_families(runtime_modules):
    runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    provider_payload = run_json("manifest", "provider")
    models = run_json("models", "list", "--validated")["models"]
    family_by_model = {model["id"]: model.get("model_family") for model in models}
    declared_families = provider_payload["model_families"]
    model_families = {
        family for family in family_by_model.values() if family is not None
    }
    assert set(declared_families) == model_families
    assert len(declared_families) == len(model_families)
    expected = {
        "tts-qwen": {
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base": "qwen.base",
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": "qwen.voice_design",
        },
        "tts-indextts": {
            "IndexTeam/IndexTTS-1.5": "indextts.v1",
            "IndexTeam/IndexTTS-2": "indextts.v2",
        },
        "tts-voxcpm": {
            "openbmb/VoxCPM2": "voxcpm.v2",
            "openbmb/VoxCPM1.5": "voxcpm.legacy",
        },
        "tts-cosyvoice": {
            "iic/CosyVoice2-0.5B": "cosyvoice.instruct2",
            "iic/CosyVoice-300M-SFT": "cosyvoice.sft",
        },
    }.get(runtime_dir, {})
    for model_id, family in expected.items():
        assert family_by_model[model_id] == family


def test_runtime_providers_do_not_expose_model_language_or_voice_keys(
    runtime_modules,
):
    _runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    forbidden_keys = {
        "default_language",
        "language_aliases",
        "language_modes",
        "language_support_notes",
        "preset_voices",
        "preset_voice_details",
        "supported_chinese_dialects",
        "supported_languages",
    }

    assert forbidden_keys.isdisjoint(run_json("manifest", "provider"))


def test_runtime_manifest_models_validated_status(runtime_modules):
    _runtime_dir, provider_name, _domain, _pkg, run_json = runtime_modules
    payload = run_json("models", "list", "--validated")
    assert payload["provider"] == provider_name
    assert payload["models"], "every runtime ships at least one validated model"
    for entry in payload["models"]:
        assert entry["status"] == "validated"
        assert "downloaded" in entry


def test_kokoro_preset_voice_details_cover_every_voice(runtime_modules):
    runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    if runtime_dir != "tts-kokoro":
        pytest.skip("kokoro-specific voice catalogue")

    payload = run_json("models", "list", "--validated")
    for model in payload["models"]:
        voices = model["preset_voices"]
        details = model["preset_voice_details"]
        assert len(details) == len(voices)
        assert {item["speaker"] for item in details} == set(voices)
        for detail in details:
            assert detail["description"]
            assert detail["native_language"]
            assert detail["gender"] in {"female", "male"}
            assert detail["recommended_scenarios"]
            assert detail["source_notes"]

    v10 = next(
        model for model in payload["models"] if model["id"] == "hexgrad/Kokoro-82M"
    )
    v10_by_speaker = {item["speaker"]: item for item in v10["preset_voice_details"]}
    assert v10_by_speaker["af_heart"]["description"].startswith(
        "flagship warm female preset from the Kokoro v1.0 native voice set"
    )
    assert v10_by_speaker["af_bella"]["overall_grade"] == "A-"
    assert v10_by_speaker["af_bella"]["training_duration"] == "HH hours"

    v11 = next(
        model
        for model in payload["models"]
        if model["id"] == "hexgrad/Kokoro-82M-v1.1-zh"
    )
    v11_by_speaker = {item["speaker"]: item for item in v11["preset_voice_details"]}
    assert v11_by_speaker["zf_001"]["catalog_number"] == "001"
    assert v11_by_speaker["af_maple"]["native_language"] == "English (American)"


def test_runtime_models_validated_empty_dirs_have_no_path(runtime_modules):
    _runtime_dir, _provider_name, _domain, _pkg, run_json = runtime_modules
    payload = run_json("models", "list", "--validated")
    for entry in payload["models"]:
        # tmp MODOFORGE_HOME means no model directories exist yet.
        assert entry["downloaded"] is False
        assert "path" not in entry


# ── Per-runtime configure_runtime_environment env-var test ──────────


@pytest.mark.parametrize(
    "runtime_dir,module_name,domain",
    [(r[0], r[1], r[3]) for r in _RUNTIMES],
    ids=[r[0] for r in _RUNTIMES],
)
def test_runtime_environment_uses_domain_cache(
    runtime_dir,
    module_name,
    domain,
    tmp_path,
    monkeypatch,
):
    src = ROOT / "runtimes" / runtime_dir / "src"
    monkeypatch.syspath_prepend(str(src))
    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "."):
            sys.modules.pop(name, None)
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path))
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path / "models"))
    for key in (
        "XDG_CACHE_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TORCH_HOME",
        "MODELSCOPE_CACHE",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",
    ):
        monkeypatch.delenv(key, raising=False)

    env_module = importlib.import_module(f"{module_name}.runtime")
    env_module.configure_runtime_environment()

    cache = tmp_path / "models" / domain / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    if (cache / "huggingface").exists():
        assert os.environ["HF_HOME"] == str(cache / "huggingface")
        assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    if (cache / "torch").exists():
        assert os.environ["TORCH_HOME"] == str(cache / "torch")
        assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    else:
        assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
    if (cache / "modelscope").exists():
        assert os.environ["MODELSCOPE_CACHE"] == str(cache / "modelscope")
    # No reference to the legacy global ``shared/`` cache should remain.
    for key in (
        "XDG_CACHE_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TORCH_HOME",
        "MODELSCOPE_CACHE",
    ):
        value = os.environ.get(key)
        if value is None:
            continue
        assert "/shared/" not in value


# ── Sync script must keep vendored copies aligned ───────────────────


def test_sync_tts_runtime_common_check_passes():
    subprocess.run(
        [sys.executable, "runtime-common/scripts/sync_packages.py", ".", "--check"],
        cwd=ROOT, check=True,
    )
