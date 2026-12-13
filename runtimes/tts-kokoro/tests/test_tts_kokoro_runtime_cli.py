"""CLI, manifest, and session contract tests for modoforge-tts-kokoro-runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL
from modoforge_runtime_protocol.tts import DESIGN, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV
from modoforge_runtime_server_common.tts.schema import SpeechRequest
from modoforge_runtime_server_common.tts.service import EngineSession

from modoforge_tts_kokoro_runtime import cli, device, param, providers, runtime

_FORBIDDEN_PROVIDER_KEYS = frozenset({
    "default_language",
    "language_aliases",
    "language_modes",
    "language_support_notes",
    "preset_voices",
    "preset_voice_details",
    "supported_chinese_dialects",
    "supported_languages",
})


class StubKokoroProvider:
    name = "kokoro"

    def __init__(self) -> None:
        self.synthesize_calls: list[dict] = []
        self.freeze_voice_calls: list[dict] = []
        self.download_calls: list[str] = []
        self.download_error: Exception | None = None

    def synthesize(
        self,
        *,
        text,
        output,
        voice=None,
        language=None,
        sample_rate=None,
        speed=None,
        engine_options=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "voice": voice,
            "language": language,
            "sample_rate": sample_rate,
            "speed": speed,
            "engine_options": dict(engine_options or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def preload(self, *, model, device, load_options):
        return None

    def download_model(self, *, model, progress=None):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error
        if progress is not None:
            progress("stub asset: ready")

    def freeze_voice(self, *, model, device, voice, blend, output):
        self.freeze_voice_calls.append({
            "model": model,
            "device": device,
            "voice": voice,
            "blend": blend,
            "output": str(output),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"pt")


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubKokoroProvider:
    stub = StubKokoroProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "kokoro", lambda: stub)
    return stub


def test_synthesize_segments_use_native_voice_selectors(
    stub_provider: StubKokoroProvider, tmp_path: Path,
) -> None:
    voice_file = tmp_path / "voice.pt"
    voice_file.write_bytes(b"pt")
    manifest = tmp_path / "segments.json"
    manifest.write_text(json.dumps({
        "segments": [
            {"id": "preset", "text": "hello", "voice": "af_bella"},
            {"id": "blend", "text": "hi", "blend": "af_bella=0.6,am_michael=0.4"},
            {"id": "file", "text": "yo", "voice_file": str(voice_file)},
        ]
    }), encoding="utf-8")

    assert cli.main([
        "synthesize-segments",
        "--provider", "kokoro",
        "--model", "hexgrad/Kokoro-82M",
        "--device", "cpu",
        "--input-json", str(manifest),
        "--output-dir", str(tmp_path / "wavs"),
        "--output-json", str(tmp_path / "result.json"),
    ]) == 0
    calls = stub_provider.synthesize_calls
    assert calls[0]["voice"] == "af_bella"
    assert calls[1]["engine_options"]["blend"] == "af_bella=0.6,am_michael=0.4"
    assert calls[2]["engine_options"]["voice_file"] == str(voice_file)


def test_design_freezes_voice_file(
    stub_provider: StubKokoroProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_dir = tmp_path / "artifacts"

    assert cli.main([
        "design",
        "--provider", "kokoro",
        "--model", "hexgrad/Kokoro-82M",
        "--device", "cpu",
        "--voice", "af_bella",
        "--language", "en-us",
        "--artifact-dir", str(artifact_dir),
    ]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "mode": "freeze-file",
        "model": "hexgrad/Kokoro-82M",
        "args": {"voice-file": "voice.pt", "language": "en-us"},
    }
    assert (artifact_dir / "voice.pt").read_bytes() == b"pt"
    assert stub_provider.freeze_voice_calls == [{
        "model": "hexgrad/Kokoro-82M",
        "device": "cpu",
        "voice": "af_bella",
        "blend": None,
        "output": str(artifact_dir / "voice.pt"),
    }]


def test_session_top_level_fields_and_omitted_optional_args(
    stub_provider: StubKokoroProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_kokoro_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-kokoro")

    session = EngineSession(
        provider_name="kokoro",
        model="hexgrad/Kokoro-82M",
        device="cpu",
        load_options={},
    )
    req_conflict = SpeechRequest(
        model="hexgrad/Kokoro-82M",
        input="hi",
        voice="af_bella",
        speed=1.2,
        extra_body={"modoforge": {
            "output": str(tmp_path / "conflict.wav"),
            "voice": "am_michael",
            "speed": 0.5,
            "extra_inference_args": {"speed": 0.2},
        }},
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(session.synthesize_one(req_conflict))

    first = stub_provider.synthesize_calls[0]
    assert first["voice"] == "af_bella"
    assert first["speed"] == 1.2
    assert first["engine_options"] == {}
    assert "modoforge.voice" in caplog.text
    assert "modoforge.speed" in caplog.text
    assert "extra_inference_args" in caplog.text

    minimal_out = tmp_path / "minimal.wav"
    req_minimal = SpeechRequest(
        model="hexgrad/Kokoro-82M",
        input="hi",
        voice="af_bella",
        extra_body={"modoforge": {"output": str(minimal_out)}},
    )
    result = asyncio.run(session.synthesize_one(req_minimal))
    assert result["output"] == str(minimal_out)
    second = stub_provider.synthesize_calls[1]
    assert second["voice"] == "af_bella"
    assert second["sample_rate"] is None


def test_protocol_manifest_real_signatures_and_preset_voice_catalogue(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == (
            "model", "progress",
        )
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubKokoroProvider.synthesize).parameters
        assert [
            (name, p.default is inspect.Signature.empty) for name, p in real_params.items()
        ] == [
            (name, p.default is inspect.Signature.empty) for name, p in stub_params.items()
        ]

    modoforge_sources = {
        token.partition(".")[2]
        for spec in param.PARAMS.values()
        for token in spec.request_sources
        if token.startswith("modoforge.")
    }
    assert "output" in modoforge_sources
    design_required = {
        parameter.key for parameter in param.COMMANDS["design"].parameters if parameter.required
    }
    assert {flag.name[2:] for flag in DESIGN.flags if flag.required} <= design_required

    assert cli.main(["manifest", "provider"]) == 0
    provider_payload = json.loads(capsys.readouterr().out)
    assert provider_payload["runtime"] == "tts-kokoro"
    assert provider_payload["provider"] == "kokoro"
    assert "supported_models" not in provider_payload
    assert "parameters" not in provider_payload
    assert "parameter_specs" not in provider_payload
    assert _FORBIDDEN_PROVIDER_KEYS.isdisjoint(provider_payload)

    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    assert json.loads(capsys.readouterr().out)["supported_models"]

    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    input_path.write_text('{"profile": "test"}\n', encoding="utf-8")
    assert cli.main([
        "manifest", "install", "--input", str(input_path), "--output", str(output_path),
    ]) == 0
    assert {"parameters", "parameter_specs", "providers"}.isdisjoint(
        json.loads(output_path.read_text(encoding="utf-8"))
    )

    assert cli.main(["models", "list", "--validated"]) == 0
    models_payload = json.loads(capsys.readouterr().out)
    assert models_payload["provider"] == "kokoro"
    models = models_payload["models"]
    assert models
    declared_families = provider_payload["model_families"]
    model_families = {entry["model_family"] for entry in models if entry.get("model_family")}
    assert set(declared_families) == model_families
    assert len(declared_families) == len(model_families)

    for model in models:
        assert model["status"] == "validated"
        assert model["downloaded"] is False
        assert "path" not in model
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

    v10 = next(model for model in models if model["id"] == "hexgrad/Kokoro-82M")
    v10_by_speaker = {item["speaker"]: item for item in v10["preset_voice_details"]}
    assert v10_by_speaker["af_heart"]["description"].startswith(
        "flagship warm female preset from the Kokoro v1.0 native voice set"
    )
    assert v10_by_speaker["af_bella"]["overall_grade"] == "A-"
    assert v10_by_speaker["af_bella"]["training_duration"] == "HH hours"

    v11 = next(model for model in models if model["id"] == "hexgrad/Kokoro-82M-v1.1-zh")
    v11_by_speaker = {item["speaker"]: item for item in v11["preset_voice_details"]}
    assert v11_by_speaker["zf_001"]["catalog_number"] == "001"
    assert v11_by_speaker["af_maple"]["native_language"] == "English (American)"


def test_models_download_commands(
    stub_provider: StubKokoroProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "kokoro")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="kokoro", model=default)

    assert cli.main(["models", "pull", "--model", default]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Model downloads" in lines
    assert "  runtime   tts-kokoro" in lines
    assert "  providers tts:kokoro" in lines
    assert "[1/1] kokoro" in lines
    assert f"  model    {default}" in lines
    assert "  detail   stub asset: ready" in lines
    assert any(line.startswith("  status   OK ready") for line in lines)

    assert cli.main(pull) == 0
    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="kokoro", all=True)) == 0
    assert stub_provider.download_calls[3:] == list(runtime.RUNTIME.model_ids("tts", "kokoro"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "kokoro"],
        [*MODELS_PREFETCH.argv(), "--model", default],
    ):
        with pytest.raises(SystemExit) as exit_info:
            parser.parse_args(rejected)
        assert exit_info.value.code == 2

    count_before = len(stub_provider.download_calls)
    stub_provider.download_error = MissingDependencyError("extra absent")
    assert cli.main(MODELS_PREFETCH.argv()) == 10
    assert len(stub_provider.download_calls) == count_before + 1


def test_configure_runtime_environment_sets_domain_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path / "models"))

    runtime.configure_runtime_environment()

    cache = tmp_path / "models" / "tts_kokoro" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
