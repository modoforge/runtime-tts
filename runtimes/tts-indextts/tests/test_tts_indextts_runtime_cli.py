"""CLI, provider, manifest, and session tests for modoforge-tts-indextts-runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import shlex
from pathlib import Path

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

from modoforge_tts_indextts_runtime import cli, device, param, providers, runtime
from modoforge_tts_indextts_runtime.providers import engine as indextts_engine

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


class StubIndexTTSProvider:
    name = "indextts"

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
        emotion=None,
        engine_options=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "reference_audio": str(reference_audio) if reference_audio else None,
            "emotion": emotion,
            "engine_options": dict(engine_options or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubIndexTTSProvider:
    stub = StubIndexTTSProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "indextts", lambda: stub)
    return stub


def test_synthesize_forwards_load_and_generation_options(
    stub_provider: StubIndexTTSProvider, tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"ref")
    output = tmp_path / "output.wav"

    assert cli.main([
        "synthesize",
        "--provider", "indextts",
        "--model", "IndexTeam/IndexTTS-2",
        "--device", "cpu",
        "--input", "你好",
        "--output", str(output),
        "--reference-audio", str(reference),
        "--emotion", "sad",
        "--fp16",
        "--use-deepspeed",
        "--emo-vector", "0,0,0.8,0,0,0,0,0",
        "--emo-alpha", "0.6",
        "--top-p", "0.8",
        "--no-do-sample",
    ]) == 0

    assert output.read_bytes() == b"wav"
    assert stub_provider.preload_calls == [{
        "model": "IndexTeam/IndexTTS-2",
        "device": "cpu",
        "load_options": {"use_fp16": True, "use_deepspeed": True},
    }]
    call = stub_provider.synthesize_calls[0]
    assert call["reference_audio"] == str(reference)
    assert call["emotion"] == "sad"
    assert call["engine_options"] == {
        "emo_vector": [0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
        "emo_alpha": 0.6,
        "top_p": 0.8,
        "no_do_sample": True,
        "do_sample": False,
    }


def test_clone_emits_relative_reference_descriptor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"ref")
    artifact_dir = tmp_path / "artifacts"

    assert cli.main([
        "clone",
        "--provider", "indextts",
        "--model", "IndexTeam/IndexTTS-1.5",
        "--device", "cpu",
        "--reference-audio", str(reference),
        "--artifact-dir", str(artifact_dir),
    ]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "mode": "reference-zero-shot",
        "model": "IndexTeam/IndexTTS-1.5",
        "args": {"reference-audio": "reference.wav"},
    }
    assert (artifact_dir / "reference.wav").read_bytes() == b"ref"


def test_session_resolves_sampling_flags_to_engine_options(
    stub_provider: StubIndexTTSProvider, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_indextts_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-indextts")
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")

    req = SpeechRequest(
        model="IndexTeam/IndexTTS-2",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "do_sample": True,
            "no_do_sample": True,
        }},
    )
    session = EngineSession(
        provider_name="indextts",
        model="IndexTeam/IndexTTS-2",
        device="cpu",
        load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    assert stub_provider.synthesize_calls[0]["engine_options"] == {
        "do_sample": True,
        "no_do_sample": True,
    }


def test_provider_translates_no_do_sample_and_reports_missing_model_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class FakeEngine:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def infer(self, **kwargs) -> None:
            self.calls.append(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"fake-wav-bytes")

    fake_engine = FakeEngine()
    provider = indextts_engine.IndexTTSProvider()
    provider._engine = fake_engine
    provider._is_v2 = False
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")

    provider.synthesize(
        text="hi",
        output=tmp_path / "out.wav",
        reference_audio=ref_audio,
        emotion=None,
        engine_options={"do_sample": True, "no_do_sample": True, "temperature": 0.6},
    )

    assert fake_engine.calls[0]["do_sample"] is False
    assert fake_engine.calls[0]["temperature"] == 0.6
    assert "no_do_sample" not in fake_engine.calls[0]

    model = runtime.RUNTIME.provider_metadata("tts", "indextts")["default_model"]
    expected_argv = [*MODELS_PULL.argv(provider="indextts", model=model), ENVELOPE_ERROR_FLAG]
    requested: list[dict] = []

    class Declared:
        @staticmethod
        def argv(**values) -> list[str]:
            requested.append(values)
            return [*MODELS_PULL.argv(**values), ENVELOPE_ERROR_FLAG]

    monkeypatch.setattr(indextts_engine, "MODELS_PULL", Declared)
    monkeypatch.setattr(indextts_engine, "indextts_model_dir", lambda _model: tmp_path / "absent")

    with pytest.raises(InvalidArgumentError) as error:
        indextts_engine.IndexTTSProvider._resolve_model_dir(model)

    hint = str(error.value).split("`")[1]
    assert requested == [{"provider": "indextts", "model": model}]
    assert hint == " ".join(expected_argv)
    assert cli.build_cli().parser.parse_args(shlex.split(hint)).model == model


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubIndexTTSProvider.synthesize).parameters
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
    assert provider_payload["runtime"] == "tts-indextts"
    assert provider_payload["provider"] == "indextts"
    assert provider_payload["default_model"] == "IndexTeam/IndexTTS-1.5"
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
    assert models_payload["provider"] == "indextts"
    families = {entry["id"]: entry["model_family"] for entry in models_payload["models"]}
    assert all(families.values())
    assert families["IndexTeam/IndexTTS-1.5"] == "indextts.v1"
    assert families["IndexTeam/IndexTTS-2"] == "indextts.v2"
    declared_families = provider_payload["model_families"]
    assert set(declared_families) == set(families.values())
    assert len(declared_families) == len(set(families.values()))
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry


def test_models_download_commands(
    stub_provider: StubIndexTTSProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "indextts")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="indextts", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:indextts" in pull_lines and "[1/1] indextts" in pull_lines

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="indextts", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "indextts"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "indextts"],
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

    cache = tmp_path / "models" / "tts_indextts" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["MODELSCOPE_CACHE"] == str(cache / "modelscope")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    assert "HF_HOME" not in os.environ
