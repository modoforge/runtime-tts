"""CLI, manifest, and session contract tests for modoforge-tts-chatterbox-runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL
from modoforge_runtime_protocol.tts import CLONE, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV
from modoforge_runtime_server_common.tts.schema import SpeechRequest
from modoforge_runtime_server_common.tts.service import EngineSession

from modoforge_tts_chatterbox_runtime import cli, device, param, providers, runtime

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


class StubChatterboxProvider:
    name = "chatterbox"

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
        reference_audio=None,
        language=None,
        sample_rate=None,
        exaggeration=None,
        cfg_weight=None,
        temperature=None,
        repetition_penalty=None,
        min_p=None,
        top_p=None,
        top_k=None,
        norm_loudness=None,
        seed=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": Path(output),
            "reference_audio": reference_audio,
            "language": language,
            "sample_rate": sample_rate,
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
            "min_p": min_p,
            "top_p": top_p,
            "top_k": top_k,
            "norm_loudness": norm_loudness,
            "seed": seed,
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubChatterboxProvider:
    stub = StubChatterboxProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "chatterbox", lambda: stub)
    return stub


def test_synthesize_forwards_load_and_generation_options(
    stub_provider: StubChatterboxProvider, tmp_path: Path,
) -> None:
    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"ref")
    output = tmp_path / "out.wav"

    rc = cli.main([
        "synthesize",
        "--provider", "chatterbox",
        "--model", "ResembleAI/chatterbox-multilingual",
        "--device", "cpu",
        "--input", "你好世界",
        "--output", str(output),
        "--reference-audio", str(reference),
        "--language", "zh",
        "--sample-rate", "24000",
        "--exaggeration", "0.7",
        "--cfg-weight", "0.3",
        "--temperature", "0.8",
        "--repetition-penalty", "1.2",
        "--min-p", "0.05",
        "--top-p", "0.95",
        "--top-k", "1000",
        "--no-norm-loudness",
        "--seed", "42",
        "--multilingual-t3-model", "v3",
    ])

    assert rc == 0
    assert output.read_bytes() == b"wav"
    assert stub_provider.preload_calls == [{
        "model": "ResembleAI/chatterbox-multilingual",
        "device": "cpu",
        "load_options": {"multilingual_t3_model": "v3"},
    }]
    assert stub_provider.synthesize_calls == [{
        "text": "你好世界",
        "output": output,
        "reference_audio": reference,
        "language": "zh",
        "sample_rate": 24000,
        "exaggeration": 0.7,
        "cfg_weight": 0.3,
        "temperature": 0.8,
        "repetition_penalty": 1.2,
        "min_p": 0.05,
        "top_p": 0.95,
        "top_k": 1000,
        "norm_loudness": False,
        "seed": 42,
    }]


def test_synthesize_rejects_empty_input_and_relative_output(
    stub_provider: StubChatterboxProvider, tmp_path: Path,
) -> None:
    assert cli.main([
        "synthesize",
        "--provider", "chatterbox",
        "--model", "ResembleAI/chatterbox",
        "--device", "cpu",
        "--input", "   ",
        "--output", str(tmp_path / "out.wav"),
    ]) == 20
    assert cli.main([
        "synthesize",
        "--provider", "chatterbox",
        "--model", "ResembleAI/chatterbox",
        "--device", "cpu",
        "--input", "hello",
        "--output", "relative.wav",
    ]) == 20
    assert stub_provider.preload_calls == []
    assert stub_provider.synthesize_calls == []


def test_clone_emits_relative_reference_descriptor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"ref")
    artifact_dir = tmp_path / "artifacts"

    rc = cli.main([
        "clone",
        "--provider", "chatterbox",
        "--model", "ResembleAI/chatterbox-multilingual",
        "--device", "cpu",
        "--reference-audio", str(reference),
        "--language", "zh",
        "--artifact-dir", str(artifact_dir),
    ])

    assert rc == 0
    assert (artifact_dir / "reference.wav").read_bytes() == b"ref"
    assert json.loads(capsys.readouterr().out) == {
        "mode": "reference-zero-shot",
        "model": "ResembleAI/chatterbox-multilingual",
        "args": {"reference-audio": "reference.wav", "language": "zh"},
    }


def test_session_resolves_chatterbox_params_to_provider_kwargs(
    stub_provider: StubChatterboxProvider, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_chatterbox_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-chatterbox")
    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"ref")
    out_path = tmp_path / "out.wav"

    session = EngineSession(
        provider_name="chatterbox",
        model="ResembleAI/chatterbox-multilingual",
        device="cpu",
        load_options={"multilingual_t3_model": "v3"},
    )
    req = SpeechRequest(
        model="ResembleAI/chatterbox-multilingual",
        input="hello",
        extra_body={"modoforge": {
            "output": str(out_path),
            "reference_audio": str(reference),
            "language": "zh",
            "exaggeration": 0.65,
            "cfg_weight": 0.4,
            "norm_loudness": False,
        }},
    )
    result = asyncio.run(session.synthesize_one(req))

    assert result["output"] == str(out_path)
    assert stub_provider.preload_calls[0]["load_options"] == {"multilingual_t3_model": "v3"}
    call = stub_provider.synthesize_calls[0]
    assert call["text"] == "hello"
    assert call["output"] == out_path
    assert call["reference_audio"] == reference
    assert call["language"] == "zh"
    assert call["exaggeration"] == 0.65
    assert call["cfg_weight"] == 0.4
    assert call["norm_loudness"] is False


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubChatterboxProvider.synthesize).parameters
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
    assert provider_payload["runtime"] == "tts-chatterbox"
    assert provider_payload["provider"] == "chatterbox"
    assert "supported_models" not in provider_payload
    assert "parameters" not in provider_payload
    assert "parameter_specs" not in provider_payload
    assert _FORBIDDEN_PROVIDER_KEYS.isdisjoint(provider_payload)
    assert "chatterbox_multilingual" not in provider_payload["tts_capabilities"]
    assert "generation_control_chatterbox_turbo" not in provider_payload["tts_capabilities"]

    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    assert json.loads(capsys.readouterr().out)["supported_models"]

    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    input_path.write_text('{"profile": "test"}\n', encoding="utf-8")
    assert cli.main([
        "manifest", "install", "--input", str(input_path), "--output", str(output_path),
    ]) == 0
    install_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert {"parameters", "parameter_specs", "providers"}.isdisjoint(install_payload)

    assert cli.main(["models", "list", "--validated"]) == 0
    models_payload = json.loads(capsys.readouterr().out)
    assert models_payload["provider"] == "chatterbox"
    families = {entry["id"]: entry["model_family"] for entry in models_payload["models"]}
    assert families == {
        "ResembleAI/chatterbox": "chatterbox.classic",
        "ResembleAI/chatterbox-multilingual": "chatterbox.multilingual",
        "ResembleAI/chatterbox-turbo": "chatterbox.turbo",
    }
    declared_families = provider_payload["model_families"]
    assert set(declared_families) == set(families.values())
    assert len(declared_families) == len(set(families.values()))
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry


def test_models_download_commands(
    stub_provider: StubChatterboxProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "chatterbox")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="chatterbox", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:chatterbox" in pull_lines and "[1/1] chatterbox" in pull_lines

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="chatterbox", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "chatterbox"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "chatterbox"],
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

    cache = tmp_path / "models" / "tts_chatterbox" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
