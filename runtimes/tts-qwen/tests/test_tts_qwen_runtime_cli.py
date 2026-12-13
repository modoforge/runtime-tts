"""CLI, manifest, and session contract tests for modoforge-tts-qwen-runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from pathlib import Path

import pytest
from modoforge_runtime_common import device as common_device
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL
from modoforge_runtime_protocol.tts import (
    CLONE,
    DESIGN,
    RUNTIME_NAME_ENV,
    RUNTIME_PACKAGE_ENV,
)
from modoforge_runtime_server_common.tts.schema import SpeechRequest
from modoforge_runtime_server_common.tts.service import EngineSession

from modoforge_tts_qwen_runtime import cli, device, param, providers, runtime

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


class StubQwenProvider:
    name = "qwen"

    def __init__(self) -> None:
        self.preload_calls: list[dict] = []
        self.synthesize_calls: list[dict] = []
        self.voice_prompt_calls: list[dict] = []
        self.model_inspections: list[dict] = []
        self.download_calls: list[str] = []
        self.download_error: Exception | None = None

    def synthesize(
        self,
        *,
        text,
        output,
        voice="provider-default-voice",
        instructions=None,
        language="provider-default-language",
        reference_audio=None,
        reference_text=None,
        voice_file=None,
        sample_rate=None,
        extra_inference_args=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "voice": voice,
            "instructions": instructions,
            "language": language,
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "voice_file": str(voice_file) if voice_file else None,
            "sample_rate": sample_rate,
            "extra_inference_args": dict(extra_inference_args or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def create_voice_prompt(
        self,
        *,
        model,
        device,
        reference_audio,
        reference_text,
        x_vector_only,
        output,
    ):
        self.voice_prompt_calls.append({
            "model": model,
            "device": device,
            "reference_audio": str(reference_audio),
            "reference_text": reference_text,
            "x_vector_only": x_vector_only,
            "output": str(output),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"voice-prompt")

    def preload(self, *, model, device, load_options):
        self.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def inspect_model(self, *, model, device, dtype=None, attn_implementation=None):
        kind = "voice_design"
        speakers: list[str] = []
        if "CustomVoice" in model:
            kind = "custom_voice"
            speakers = ["Vivian", "Serena"]
        elif "Base" in model:
            kind = "base"
        self.model_inspections.append({
            "model": model,
            "device": device,
            "dtype": dtype,
            "attn_implementation": attn_implementation,
            "kind": kind,
            "speakers": speakers,
        })
        return {"kind": kind, "speakers": speakers, "model_path": model}

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubQwenProvider:
    stub = StubQwenProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "qwen", lambda: stub)
    return stub


def test_doctor_and_device_rejection(
    stub_provider: StubQwenProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["doctor"]) == 0
    assert f"models dir: {runtime.RUNTIME.models_root}" in capsys.readouterr().out

    monkeypatch.setattr(common_device, "available_device_families", lambda: frozenset({"cpu"}))
    with pytest.raises(common_device.InvalidArgumentError, match="not available"):
        device.resolve_device("cuda:0")


def test_synthesize_forwards_flags_voice_file_and_writes_audit(
    stub_provider: StubQwenProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        device, "resolve_runtime_device", lambda requested, _supported: requested or "cpu",
    )
    out = tmp_path / "out.wav"
    assert cli.main([
        "synthesize",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "--device", "cuda:0",
        "--voice", "Vivian",
        "--input", "hello",
        "--output", str(out),
        "--instructions", "warm",
        "--language", "Chinese",
        "--dtype", "bfloat16",
        "--attn-implementation", "flash_attention_2",
        "--sample-rate", "24000",
        "--temperature", "0.2",
        "--seed", "7",
        "--extra-inference-args", "custom_flag=true",
    ]) == 0
    assert out.read_bytes() == b"wav"
    assert stub_provider.preload_calls == [{
        "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "device": "cuda:0",
        "load_options": {
            "dtype": "bfloat16",
            "attn_implementation": "flash_attention_2",
        },
    }]
    call = stub_provider.synthesize_calls[0]
    assert call["voice"] == "Vivian"
    assert call["instructions"] == "warm"
    assert call["language"] == "Chinese"
    assert call["sample_rate"] == 24000
    assert call["extra_inference_args"] == {
        "temperature": 0.2,
        "seed": 7,
        "custom_flag": True,
    }

    modoforge_home = Path(os.environ["MODOFORGE_HOME"])
    audit_files = sorted((modoforge_home / "requests" / "tts-qwen").glob("*/*.json"))
    assert len(audit_files) == 1
    payload = json.loads(audit_files[0].read_text(encoding="utf-8"))
    assert payload["kind"] == "cli_synthesize"
    assert payload["runtime"] == "tts-qwen"
    assert payload["request"]["voice"] == "Vivian"
    assert payload["request"]["instructions"] == "warm"
    assert payload["items"][0]["provider_kwargs"]["language"] == "Chinese"
    assert payload["items"][0]["provider_kwargs"]["extra_inference_args"] == {
        "temperature": 0.2,
        "seed": 7,
        "custom_flag": True,
    }

    voice_file = tmp_path / "voice.pt"
    voice_file.write_bytes(b"prompt")
    assert cli.main([
        "synthesize",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "--input", "hi",
        "--output", str(tmp_path / "vf.wav"),
        "--voice-file", str(voice_file),
    ]) == 0
    assert stub_provider.synthesize_calls[1]["voice_file"] == str(voice_file)


def test_clone_and_design_commands(
    stub_provider: StubQwenProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"audio")
    clone_dir = tmp_path / "clone-artifacts"
    assert cli.main([
        "clone",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "--reference-audio", str(audio),
        "--language", "Chinese",
        "--x-vector-only",
        "--artifact-dir", str(clone_dir),
    ]) == 0
    assert (clone_dir / "voice.pt").read_bytes() == b"voice-prompt"
    assert json.loads(capsys.readouterr().out) == {
        "mode": "freeze-file",
        "model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "args": {"voice-file": "voice.pt", "language": "Chinese", "x-vector-only": True},
    }
    assert stub_provider.voice_prompt_calls[0]["x_vector_only"] is True

    assert cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "--instructions", "young warm voice",
        "--language", "Auto",
        "--artifact-dir", str(tmp_path / "design-vd"),
    ]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "mode": "instruction-zero-shot",
        "model": "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "args": {"instructions": "young warm voice", "language": "Auto"},
    }
    assert stub_provider.model_inspections[0]["kind"] == "voice_design"

    assert cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "--instructions", "warm and calm",
        "--voice", "Serena",
        "--artifact-dir", str(tmp_path / "design-cv"),
    ]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "mode": "instruction-zero-shot",
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "args": {"voice": "Serena", "instructions": "warm and calm", "language": "Auto"},
    }
    assert stub_provider.model_inspections[1]["kind"] == "custom_voice"
    assert stub_provider.synthesize_calls == []

    for invalid_argv in (
        [
            "design", "--provider", "qwen",
            "--model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "--instructions", "warm", "--voice", "NotARealVoice",
            "--artifact-dir", str(tmp_path / "bad-1"),
        ],
        [
            "design", "--provider", "qwen",
            "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
            "--instructions", "warm", "--voice", "Vivian",
            "--artifact-dir", str(tmp_path / "bad-2"),
        ],
        [
            "design", "--provider", "qwen",
            "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "--instructions", "warm",
            "--artifact-dir", str(tmp_path / "bad-3"),
        ],
    ):
        assert cli.main(invalid_argv) == 20


def test_session_resolves_defaults_generation_knobs_and_single_source_fields(
    stub_provider: StubQwenProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_qwen_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-qwen")

    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cpu",
        load_options={},
    )

    asyncio.run(session.synthesize_one(SpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        input="hi",
        extra_body={"modoforge": {"output": str(tmp_path / "defaults.wav")}},
    )))
    first = stub_provider.synthesize_calls[0]
    assert first["voice"] == "provider-default-voice"
    assert first["language"] == "provider-default-language"

    asyncio.run(session.synthesize_one(SpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        input="hi",
        voice="Vivian",
        extra_body={"modoforge": {
            "output": str(tmp_path / "knobs.wav"),
            "temperature": 0.6,
            "top_p": 0.8,
            "top_k": 40,
            "repetition_penalty": 1.1,
            "do_sample": True,
            "extra_inference_args": {"temperature": 0.9, "custom_flag": True},
        }},
    )))
    assert stub_provider.synthesize_calls[1]["extra_inference_args"] == {
        "temperature": 0.6,
        "top_p": 0.8,
        "top_k": 40,
        "repetition_penalty": 1.1,
        "do_sample": True,
        "custom_flag": True,
    }

    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(SpeechRequest(
            model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            input="hi",
            voice="top-voice",
            instructions="top instructions",
            extra_body={"modoforge": {
                "output": str(tmp_path / "conflict.wav"),
                "voice": "nested-voice",
                "instructions": "nested instructions",
            }},
        )))
    third = stub_provider.synthesize_calls[2]
    assert third["voice"] == "top-voice"
    assert third["instructions"] == "top instructions"
    assert "modoforge.voice" in caplog.text
    assert "modoforge.instructions" in caplog.text


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubQwenProvider.synthesize).parameters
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
    for command, name in ((CLONE, "clone"), (DESIGN, "design")):
        required_keys = {
            parameter.key for parameter in param.COMMANDS[name].parameters if parameter.required
        }
        assert {flag.name[2:] for flag in command.flags if flag.required} <= required_keys

    assert cli.main(["manifest", "provider"]) == 0
    provider_payload = json.loads(capsys.readouterr().out)
    assert provider_payload["runtime"] == "tts-qwen"
    assert provider_payload["provider"] == "qwen"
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
    assert models_payload["provider"] == "qwen"
    families = {entry["id"]: entry["model_family"] for entry in models_payload["models"]}
    assert all(families.values())
    assert families["Qwen/Qwen3-TTS-12Hz-0.6B-Base"] == "qwen.base"
    assert families["Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"] == "qwen.voice_design"
    declared_families = provider_payload["model_families"]
    assert set(declared_families) == set(families.values())
    assert len(declared_families) == len(set(families.values()))
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry


def test_models_download_commands(
    stub_provider: StubQwenProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "qwen")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="qwen", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:qwen" in pull_lines and "[1/1] qwen" in pull_lines

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="qwen", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "qwen"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "qwen"],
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

    cache = tmp_path / "models" / "tts_qwen" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
