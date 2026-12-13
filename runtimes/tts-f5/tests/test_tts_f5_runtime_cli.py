"""CLI, manifest, and session contract tests for modoforge-tts-f5-runtime."""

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
from modoforge_runtime_protocol.tts import CLONE, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV
from modoforge_runtime_server_common.tts.schema import SpeechBatchRequest, SpeechRequest
from modoforge_runtime_server_common.tts.service import EngineSession

from modoforge_tts_f5_runtime import cli, device, param, providers, runtime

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


class StubF5Provider:
    name = "f5-tts"

    def __init__(self) -> None:
        self.preload_calls: list[dict] = []
        self.synthesize_calls: list[dict] = []
        self.download_calls: list[str] = []
        self.download_error: Exception | None = None

    def preload(self, *, model, device, load_options):
        self.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def synthesize(
        self,
        *,
        text,
        output,
        reference_audio,
        reference_text,
        sample_rate=None,
        speed=None,
        engine_options=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": Path(output),
            "reference_audio": reference_audio,
            "reference_text": reference_text,
            "sample_rate": sample_rate,
            "speed": speed,
            "engine_options": engine_options,
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubF5Provider:
    stub = StubF5Provider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "f5-tts", lambda: stub)
    return stub


def test_synthesize_preserves_load_and_inference_options(
    stub_provider: StubF5Provider, tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"wav")
    output = tmp_path / "output.wav"

    assert cli.main([
        "synthesize",
        "--provider", "f5-tts",
        "--model", "F5TTS_v1_Base",
        "--device", "cpu",
        "--input", "hello",
        "--output", str(output),
        "--reference-audio", str(reference),
        "--reference-text", "reference",
        "--ckpt-file", "hf://SWivid/F5-TTS/F5TTS_v1_Base/model.safetensors",
        "--nfe-step", "40",
    ]) == 0

    assert stub_provider.preload_calls == [{
        "model": "F5TTS_v1_Base",
        "device": "cpu",
        "load_options": {
            "ckpt_file": "hf://SWivid/F5-TTS/F5TTS_v1_Base/model.safetensors",
            "ode_method": "euler",
        },
    }]
    assert stub_provider.synthesize_calls[0]["engine_options"] == {
        "nfe_step": 40,
        "sway_sampling_coef": -1.0,
    }
    assert output.read_bytes() == b"wav"


def test_clone_descriptor_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"wav")
    artifacts = tmp_path / "artifacts"

    assert cli.main([
        "clone",
        "--provider", "f5-tts",
        "--model", "F5TTS_v1_Base",
        "--device", "cpu",
        "--reference-audio", str(reference),
        "--reference-text", "reference transcript",
        "--artifact-dir", str(artifacts),
    ]) == 0

    assert (artifacts / "reference.wav").read_bytes() == b"wav"
    assert json.loads(capsys.readouterr().out) == {
        "mode": "reference-zero-shot",
        "model": "F5TTS_v1_Base",
        "args": {
            "reference-audio": "reference.wav",
            "reference-text": "reference transcript",
        },
    }


def test_session_resolves_single_batch_engine_options_and_precedence(
    stub_provider: StubF5Provider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_f5_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-f5")
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    out_path = tmp_path / "out.wav"

    session = EngineSession(
        provider_name="f5-tts",
        model="F5TTS_v1_Base",
        device="cpu",
        load_options={"ode_method": "midpoint"},
    )

    req = SpeechRequest(
        model="F5TTS_v1_Base",
        response_format="wav",
        voice="alice",
        speed=1.05,
        instructions="be cheerful",
        custom_id="0",
        input="hello world",
        extra_body={"modoforge": {
            "output": str(out_path),
            "reference_audio": str(ref_audio),
            "reference_text": "你好",
            "sample_rate": 24000,
            "speed": 9.9,
        }},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        result = asyncio.run(session.synthesize_one(req))

    assert result["output"] == str(out_path)
    assert result["voice"] == "alice"
    assert "modoforge.speed" in caplog.text
    first = stub_provider.synthesize_calls[0]
    assert first["text"] == "hello world"
    assert first["output"] == out_path
    assert first["reference_audio"] == ref_audio
    assert first["reference_text"] == "你好"
    assert first["sample_rate"] == 24000
    assert first["speed"] == 1.05
    assert "ode_method" not in (first["engine_options"] or {})

    opt_req = SpeechRequest(
        model="F5TTS_v1_Base",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "opt.wav"),
            "reference_audio": str(ref_audio),
            "reference_text": "ni hao",
            "ode_method": "midpoint",
        }},
    )
    asyncio.run(session.synthesize_one(opt_req))
    assert stub_provider.synthesize_calls[1]["engine_options"] == {"ode_method": "midpoint"}

    out0, out1 = str(tmp_path / "0.wav"), str(tmp_path / "1.wav")
    batch_req = SpeechBatchRequest(
        model="F5TTS_v1_Base",
        response_format="wav",
        items=[
            {
                "custom_id": "0",
                "input": "hello",
                "extra_body": {"modoforge": {
                    "output": out0, "reference_audio": str(ref_audio), "reference_text": "你好",
                }},
            },
            {
                "custom_id": "1",
                "input": "world",
                "extra_body": {"modoforge": {
                    "output": out1, "reference_audio": str(ref_audio), "reference_text": "你好",
                }},
            },
        ],
    )
    batch_result = asyncio.run(session.synthesize_batch(batch_req))
    assert batch_result["status"] == "completed"
    assert [it["status"] for it in batch_result["items"]] == ["completed", "completed"]
    assert {it["output"] for it in batch_result["items"]} == {out0, out1}


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubF5Provider.synthesize).parameters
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
    clone_required = {
        parameter.key for parameter in param.COMMANDS["clone"].parameters if parameter.required
    }
    assert {flag.name[2:] for flag in CLONE.flags if flag.required} <= clone_required

    assert cli.main(["manifest", "provider"]) == 0
    provider_payload = json.loads(capsys.readouterr().out)
    assert provider_payload["runtime"] == "tts-f5"
    assert provider_payload["provider"] == "f5-tts"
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
    assert models_payload["provider"] == "f5-tts"
    assert models_payload["models"]
    declared_families = provider_payload["model_families"]
    model_families = {
        entry["model_family"] for entry in models_payload["models"] if entry.get("model_family")
    }
    assert set(declared_families) == model_families
    assert len(declared_families) == len(model_families)
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry


def test_models_download_commands(
    stub_provider: StubF5Provider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "f5-tts")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="f5-tts", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:f5-tts" in pull_lines and "[1/1] f5-tts" in pull_lines

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="f5-tts", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "f5-tts"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "f5-tts"],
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

    cache = tmp_path / "models" / "tts_f5" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
