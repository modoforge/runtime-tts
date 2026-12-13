"""CLI, manifest, and session contract tests for modoforge-tts-cosyvoice-runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import shlex
import sys
from pathlib import Path
from types import ModuleType

import pytest
from modoforge_runtime_common.errors import InvalidArgumentError, MissingDependencyError
from modoforge_runtime_protocol.commands import (
    ENVELOPE_ERROR_FLAG,
    MODELS_PREFETCH,
    MODELS_PULL,
)
from modoforge_runtime_protocol.tts import CLONE, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV
from modoforge_runtime_server_common.tts.schema import SpeechRequest
from modoforge_runtime_server_common.tts.service import EngineSession

from modoforge_tts_cosyvoice_runtime import cli, device, param, providers, runtime
from modoforge_tts_cosyvoice_runtime.providers import cosyvoice as cosyvoice_provider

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


class StubCosyVoiceProvider:
    name = "cosyvoice"

    def __init__(self) -> None:
        self.preload_calls: list[dict] = []
        self.synthesize_calls: list[dict] = []
        self.download_calls: list[str] = []
        self.download_error: Exception | None = None
        self.voice_convert_calls: list[dict] = []

    def synthesize(
        self,
        *,
        text,
        output,
        voice=None,
        mode=None,
        instructions=None,
        reference_audio=None,
        reference_text=None,
        sample_rate=None,
        stream=False,
        speed=1.0,
        text_frontend=True,
        extra_inference_args=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "voice": voice,
            "mode": mode,
            "instructions": instructions,
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "sample_rate": sample_rate,
            "stream": stream,
            "speed": speed,
            "text_frontend": text_frontend,
            "extra_inference_args": dict(extra_inference_args or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav-data")

    def health_check(self):
        return True, "stub ready"

    def preload(self, *, model, device, load_options):
        self.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error

    def voice_convert(
        self,
        *,
        source_audio,
        reference_audio,
        output,
        sample_rate,
        stream,
        speed,
        extra_inference_args=None,
    ):
        self.voice_convert_calls.append({
            "source_audio": str(source_audio),
            "reference_audio": str(reference_audio),
            "output": str(output),
            "sample_rate": sample_rate,
            "stream": stream,
            "speed": speed,
            "extra_inference_args": dict(extra_inference_args or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav-data")


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubCosyVoiceProvider:
    stub = StubCosyVoiceProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "cosyvoice", lambda: stub)
    return stub


@pytest.mark.parametrize("missing", ["--provider", "--model", "--input", "--output"])
def test_synthesize_missing_required_flag_fails(tmp_path: Path, missing: str) -> None:
    argv = [
        "synthesize",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice2-0.5B",
        "--device", "cpu",
        "--input", "hello",
        "--output", str(tmp_path / "out.wav"),
        "--voice", "default",
    ]
    idx = argv.index(missing)
    del argv[idx:idx + 2]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2


def test_synthesize_with_voice_and_zero_shot(
    stub_provider: StubCosyVoiceProvider, tmp_path: Path,
) -> None:
    out = tmp_path / "out.wav"
    assert cli.main([
        "synthesize",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice2-0.5B",
        "--device", "cpu",
        "--input", "hello world",
        "--output", str(out),
        "--voice", "Cherry",
    ]) == 0
    assert out.read_bytes() == b"wav-data"
    assert stub_provider.synthesize_calls[-1]["text"] == "hello world"
    assert stub_provider.synthesize_calls[-1]["voice"] == "Cherry"

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")
    assert cli.main([
        "synthesize",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice2-0.5B",
        "--device", "cpu",
        "--input", "hello",
        "--reference-audio", str(ref_audio),
        "--reference-text", "reference transcript",
        "--output", str(tmp_path / "zero_shot.wav"),
    ]) == 0
    assert stub_provider.synthesize_calls[-1]["reference_audio"] == str(ref_audio)
    assert stub_provider.synthesize_calls[-1]["reference_text"] == "reference transcript"


def test_synthesize_segments_manifest_uses_native_speakers(
    stub_provider: StubCosyVoiceProvider, tmp_path: Path,
) -> None:
    manifest = tmp_path / "segments.json"
    manifest.write_text(json.dumps({
        "defaults": {"mode": "sft", "sample_rate": 24000},
        "segments": [
            {"id": "alice-1", "text": "你好", "voice": "中文女"},
            {"id": "bob-1", "text": "hello", "mode": "zero-shot"},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "wavs"
    result = tmp_path / "result.json"

    assert cli.main([
        "synthesize-segments",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice-300M-SFT",
        "--device", "cpu",
        "--input-json", str(manifest),
        "--output-dir", str(out_dir),
        "--output-json", str(result),
    ]) == 0
    assert result.is_file()
    assert [c["voice"] for c in stub_provider.synthesize_calls] == ["中文女", None]
    assert stub_provider.synthesize_calls[1]["mode"] == "zero-shot"


def test_synthesize_with_cosyvoice_specific_options(
    stub_provider: StubCosyVoiceProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device, "resolve_runtime_device", lambda requested, _supported: requested)
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")

    assert cli.main([
        "synthesize",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice2-0.5B",
        "--device", "cuda:0",
        "--input", "hello",
        "--reference-audio", str(ref_audio),
        "--instructions", "calm",
        "--output", str(tmp_path / "out.wav"),
        "--mode", "instruct2",
        "--stream",
        "--speed", "1.2",
        "--no-text-frontend",
        "--load-jit",
        "--load-trt",
        "--load-vllm",
        "--fp16",
        "--trt-concurrent", "2",
    ]) == 0
    call = stub_provider.synthesize_calls[-1]
    assert call["mode"] == "instruct2"
    assert call["instructions"] == "calm"
    assert call["stream"] is True
    assert call["speed"] == 1.2
    assert call["text_frontend"] is False
    assert stub_provider.preload_calls == [{
        "model": "iic/CosyVoice2-0.5B",
        "device": "cuda:0",
        "load_options": {
            "load_jit": True,
            "load_trt": True,
            "load_vllm": True,
            "fp16": True,
            "trt_concurrent": 2,
        },
    }]


def test_synthesize_validation_errors(
    stub_provider: StubCosyVoiceProvider, tmp_path: Path,
) -> None:
    for argv in (
        [
            "synthesize", "--provider", "cosyvoice", "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu", "--input", "hello", "--output", "relative_out.wav", "--voice", "Cherry",
        ],
        [
            "synthesize", "--provider", "cosyvoice", "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu", "--input", "   ", "--output", str(tmp_path / "out.wav"), "--voice", "Cherry",
        ],
        [
            "synthesize", "--provider", "nope", "--model", "x",
            "--device", "cpu", "--input", "hello", "--output", str(tmp_path / "out.wav"), "--voice", "Cherry",
        ],
        [
            "synthesize", "--provider", "cosyvoice", "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu", "--input", "hi", "--output", str(tmp_path / "out.wav"),
            "--voice", "Cherry", "--extra-inference-args", "no_equals",
        ],
    ):
        assert cli.main(argv) == 20
    assert stub_provider.preload_calls == []
    assert stub_provider.synthesize_calls == []


def test_synthesize_inference_args_and_instruct_mode(
    stub_provider: StubCosyVoiceProvider, tmp_path: Path,
) -> None:
    assert cli.main([
        "synthesize",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice-300M-Instruct",
        "--device", "cpu",
        "--input", "hi",
        "--output", str(tmp_path / "out.wav"),
        "--mode", "instruct",
        "--voice", "Cherry",
        "--instructions", "calm",
        "--extra-inference-args", "min_token_count=8",
        "--extra-inference-args", "use_kv_cache=true",
    ]) == 0
    call = stub_provider.synthesize_calls[-1]
    assert call["mode"] == "instruct"
    assert call["instructions"] == "calm"
    assert call["extra_inference_args"] == {
        "min_token_count": 8,
        "use_kv_cache": True,
    }


def test_clone_and_voice_convert_commands(
    stub_provider: StubCosyVoiceProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")
    artifact_dir = tmp_path / "artifacts"

    assert cli.main([
        "clone",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice2-0.5B",
        "--device", "cpu",
        "--reference-audio", str(ref_audio),
        "--reference-text", "transcript",
        "--artifact-dir", str(artifact_dir),
    ]) == 0
    assert (artifact_dir / "reference.wav").read_bytes() == b"wav"
    assert json.loads(capsys.readouterr().out) == {
        "mode": "reference-zero-shot",
        "model": "iic/CosyVoice2-0.5B",
        "args": {
            "reference-audio": "reference.wav",
            "reference-text": "transcript",
        },
    }

    src = tmp_path / "src.wav"
    src.write_bytes(b"src")
    out = tmp_path / "vc.wav"
    assert cli.main([
        "voice-convert",
        "--provider", "cosyvoice",
        "--model", "iic/CosyVoice-300M",
        "--device", "cpu",
        "--source-audio", str(src),
        "--reference-audio", str(ref_audio),
        "--output", str(out),
        "--extra-inference-args", "speed=1.1",
    ]) == 0
    assert out.read_bytes() == b"wav-data"
    vc_call = stub_provider.voice_convert_calls[-1]
    assert vc_call["source_audio"] == str(src)
    assert vc_call["reference_audio"] == str(ref_audio)
    assert vc_call["extra_inference_args"] == {"speed": 1.1}


def test_providers_list_and_doctor(
    stub_provider: StubCosyVoiceProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["providers", "list"]) == 0
    providers_out = capsys.readouterr().out
    assert "cosyvoice" in providers_out
    assert "iic/CosyVoice2-0.5B" in providers_out

    monkeypatch.setitem(sys.modules, "torch", None)
    assert cli.main(["doctor"]) == 0
    doctor_out = capsys.readouterr().out
    assert "modoforge-tts-cosyvoice-runtime" in doctor_out
    assert "unavailable (ModuleNotFoundError)" in doctor_out


def test_session_top_level_fields_are_single_source(
    stub_provider: StubCosyVoiceProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_cosyvoice_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-cosyvoice")

    req = SpeechRequest(
        model="iic/CosyVoice2-0.5B",
        input="hi",
        voice="top-voice",
        speed=1.4,
        instructions="top instructions",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "mode": "instruct",
            "voice": "nested-voice",
            "speed": 0.5,
            "instructions": "nested instructions",
            "extra_inference_args": {"speed": 0.2},
        }},
    )
    session = EngineSession(
        provider_name="cosyvoice",
        model="iic/CosyVoice2-0.5B",
        device="cpu",
        load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(req))

    call = stub_provider.synthesize_calls[-1]
    assert call["voice"] == "top-voice"
    assert call["speed"] == 1.4
    assert call["instructions"] == "top instructions"
    assert call["extra_inference_args"] == {"speed": 0.2}
    assert "modoforge.voice" in caplog.text
    assert "modoforge.speed" in caplog.text
    assert "modoforge.instructions" in caplog.text


def test_missing_model_reports_declared_pull_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    pkg = ModuleType("cosyvoice")
    cli_pkg = ModuleType("cosyvoice.cli")
    mod = ModuleType("cosyvoice.cli.cosyvoice")
    mod.AutoModel = object()
    pkg.cli = cli_pkg
    cli_pkg.cosyvoice = mod
    monkeypatch.setitem(sys.modules, "cosyvoice", pkg)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli", cli_pkg)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli.cosyvoice", mod)

    model = runtime.RUNTIME.provider_metadata("tts", "cosyvoice")["default_model"]
    expected_argv = [*MODELS_PULL.argv(provider="cosyvoice", model=model), ENVELOPE_ERROR_FLAG]
    requested: list[dict] = []

    class Declared:
        @staticmethod
        def argv(**values) -> list[str]:
            requested.append(values)
            return [*MODELS_PULL.argv(**values), ENVELOPE_ERROR_FLAG]

    monkeypatch.setattr(cosyvoice_provider, "MODELS_PULL", Declared)
    monkeypatch.setattr(cosyvoice_provider, "cosyvoice_models_dir", lambda: tmp_path / "absent")

    with pytest.raises(InvalidArgumentError) as error:
        cosyvoice_provider.CosyVoiceProvider().preload(model=model, device="cpu", load_options={})

    hint = str(error.value).split("`")[1]
    assert requested == [{"provider": "cosyvoice", "model": model}]
    assert hint == " ".join(expected_argv)
    assert cli.build_cli().parser.parse_args(shlex.split(hint)).model == model


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubCosyVoiceProvider.synthesize).parameters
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
    assert provider_payload["runtime"] == "tts-cosyvoice"
    assert provider_payload["provider"] == "cosyvoice"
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
    assert models_payload["provider"] == "cosyvoice"
    families = {entry["id"]: entry["model_family"] for entry in models_payload["models"]}
    assert all(families.values())
    assert families["iic/CosyVoice2-0.5B"] == "cosyvoice.instruct2"
    assert families["iic/CosyVoice-300M-SFT"] == "cosyvoice.sft"
    declared_families = provider_payload["model_families"]
    assert set(declared_families) == set(families.values())
    assert len(declared_families) == len(set(families.values()))
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry


def test_models_download_commands(
    stub_provider: StubCosyVoiceProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "cosyvoice")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="cosyvoice", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:cosyvoice" in pull_lines and "[1/1] cosyvoice" in pull_lines

    assert cli.main(["models", "pull", "--provider", "cosyvoice", "--model", default]) == 0
    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="cosyvoice", all=True)) == 0
    assert stub_provider.download_calls[3:] == list(runtime.RUNTIME.model_ids("tts", "cosyvoice"))
    assert cli.main(["models", "pull", "--provider", "cosyvoice", "--model", "nope"]) == 20
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "cosyvoice"],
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

    cache = tmp_path / "models" / "tts_cosyvoice" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["MODELSCOPE_CACHE"] == str(cache / "modelscope")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    assert "HF_HOME" not in os.environ
