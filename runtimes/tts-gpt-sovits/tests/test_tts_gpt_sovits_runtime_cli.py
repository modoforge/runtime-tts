"""CLI, manifest, and session contract tests for modoforge-tts-gpt-sovits-runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sys
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL
from modoforge_runtime_protocol.tts import CLONE, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV
from modoforge_runtime_server_common.tts.schema import SpeechRequest
from modoforge_runtime_server_common.tts.service import EngineSession

from modoforge_tts_gpt_sovits_runtime import cli, device, param, providers, runtime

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


class StubGPTSoVITSProvider:
    name = "gpt-sovits"

    def __init__(self) -> None:
        self.preload_calls: list[dict] = []
        self.synthesize_calls: list[dict] = []
        self.download_calls: list[str] = []
        self.download_error: Exception | None = None

    def synthesize(
        self,
        *,
        text,
        output,
        reference_audio,
        reference_text,
        reference_language,
        target_language="auto",
        sample_rate=None,
        text_split_method="cut0",
        top_k=15,
        top_p=1.0,
        temperature=1.0,
        repetition_penalty=1.35,
        batch_size=1,
        batch_threshold=0.75,
        split_bucket=True,
        speed=1.0,
        fragment_interval=0.3,
        seed=-1,
        parallel_infer=True,
        sample_steps=None,
        extra_inference_args=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "target_language": target_language,
            "output": str(output),
            "reference_audio": str(reference_audio),
            "reference_text": reference_text,
            "reference_language": reference_language,
            "sample_rate": sample_rate,
            "text_split_method": text_split_method,
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
            "batch_size": batch_size,
            "batch_threshold": batch_threshold,
            "split_bucket": split_bucket,
            "speed": speed,
            "fragment_interval": fragment_interval,
            "seed": seed,
            "parallel_infer": parallel_infer,
            "sample_steps": sample_steps,
            "extra_inference_args": dict(extra_inference_args or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def preload(self, *, model, device, load_options):
        self.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubGPTSoVITSProvider:
    stub = StubGPTSoVITSProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "gpt-sovits", lambda: stub)
    return stub


def _common_synth_args(tmp_path: Path) -> list[str]:
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")
    gpt_model = tmp_path / "s1.ckpt"
    gpt_model.write_bytes(b"x")
    sovits_model = tmp_path / "s2G.pth"
    sovits_model.write_bytes(b"x")
    return [
        "synthesize",
        "--provider", "gpt-sovits",
        "--device", "cpu",
        "--gpt-model", str(gpt_model),
        "--sovits-model", str(sovits_model),
        "--reference-audio", str(ref_audio),
        "--reference-text", "参考",
        "--reference-language", "zh",
        "--input", "你好",
        "--target-language", "zh",
        "--output", str(tmp_path / "out.wav"),
    ]


@pytest.mark.parametrize(
    "missing",
    [
        "--provider", "--gpt-model", "--sovits-model",
        "--reference-audio", "--reference-text", "--reference-language",
        "--input", "--target-language", "--output",
    ],
)
def test_synthesize_missing_required_flag_fails(tmp_path: Path, missing: str) -> None:
    argv = _common_synth_args(tmp_path)
    idx = argv.index(missing)
    del argv[idx:idx + 2]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2


def test_synthesize_defaults_and_relative_path_validation(
    stub_provider: StubGPTSoVITSProvider, tmp_path: Path,
) -> None:
    assert cli.main(_common_synth_args(tmp_path)) == 0
    assert (tmp_path / "out.wav").read_bytes() == b"wav"
    call = stub_provider.synthesize_calls[-1]
    assert call["text"] == "你好"
    assert call["reference_text"] == "参考"
    assert call["target_language"] == "zh"
    assert call["top_k"] == 15
    assert call["top_p"] == 1.0
    assert call["temperature"] == 1.0
    assert call["repetition_penalty"] == 1.35
    assert call["batch_size"] == 1
    assert call["split_bucket"] is True
    assert call["parallel_infer"] is True
    assert call["text_split_method"] == "cut0"
    assert call["extra_inference_args"] == {}
    assert call["speed"] == 1.0

    bad = _common_synth_args(tmp_path)
    bad[bad.index("--gpt-model") + 1] = "relative.ckpt"
    assert cli.main(bad) == 20
    assert len(stub_provider.synthesize_calls) == 1


def test_synthesize_engine_flags_propagate(
    stub_provider: StubGPTSoVITSProvider, tmp_path: Path,
) -> None:
    argv = _common_synth_args(tmp_path) + [
        "--top-k", "20",
        "--top-p", "0.7",
        "--temperature", "0.6",
        "--repetition-penalty", "1.2",
        "--batch-size", "4",
        "--batch-threshold", "0.5",
        "--no-split-bucket",
        "--speed", "1.1",
        "--fragment-interval", "0.5",
        "--seed", "42",
        "--no-parallel-infer",
        "--sample-steps", "32",
        "--fp16",
        "--text-split-method", "cut5",
        "--extra-inference-args", "streaming_mode=false",
        "--extra-inference-args", "min_chunk_length=16",
    ]
    assert cli.main(argv) == 0
    call = stub_provider.synthesize_calls[-1]
    assert call["top_k"] == 20
    assert call["top_p"] == 0.7
    assert call["temperature"] == 0.6
    assert call["repetition_penalty"] == 1.2
    assert call["batch_size"] == 4
    assert call["batch_threshold"] == 0.5
    assert call["split_bucket"] is False
    assert call["speed"] == 1.1
    assert call["fragment_interval"] == 0.5
    assert call["seed"] == 42
    assert call["parallel_infer"] is False
    assert call["sample_steps"] == 32
    assert stub_provider.preload_calls[0]["load_options"]["fp16"] is True
    assert call["text_split_method"] == "cut5"
    assert call["extra_inference_args"] == {
        "streaming_mode": False,
        "min_chunk_length": 16,
    }


def test_clone_writes_artifacts_and_emits_stdout_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")
    gpt_model = tmp_path / "s1.ckpt"
    gpt_model.write_bytes(b"x")
    sovits_model = tmp_path / "s2G.pth"
    sovits_model.write_bytes(b"x")
    artifact_dir = tmp_path / "artifacts"

    assert cli.main([
        "clone",
        "--provider", "gpt-sovits",
        "--device", "cpu",
        "--gpt-model", str(gpt_model),
        "--sovits-model", str(sovits_model),
        "--reference-audio", str(ref_audio),
        "--reference-text", "参考",
        "--reference-language", "zh",
        "--artifact-dir", str(artifact_dir),
    ]) == 0
    assert (artifact_dir / "reference.wav").read_bytes() == b"wav"
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "mode": "freeze-file",
        "gpt-model": str(gpt_model.resolve()),
        "sovits-model": str(sovits_model.resolve()),
        "args": {
            "reference-audio": "reference.wav",
            "reference-text": "参考",
            "reference-language": "zh",
        },
    }


def test_providers_list_and_doctor(
    stub_provider: StubGPTSoVITSProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["providers", "list"]) == 0
    providers_out = capsys.readouterr().out
    assert "gpt-sovits" in providers_out
    assert "gpt-sovits-v4" in providers_out

    monkeypatch.setitem(sys.modules, "torch", None)
    assert cli.main(["doctor"]) == 0
    doctor_out = capsys.readouterr().out
    assert "modoforge-tts-gpt-sovits-runtime" in doctor_out
    assert "models/tts_gpt_sovits/pretrained:" in doctor_out

    assert cli.main(["doctor", "--environment-only"]) == 0
    env_only_out = capsys.readouterr().out
    assert "models/tts_gpt_sovits/pretrained:" not in env_only_out
    assert "third_party/GPT-SoVITS:" in env_only_out
    assert "tts providers:" in env_only_out


def test_session_speed_is_top_only_and_extra_inference_args_stay_separate(
    stub_provider: StubGPTSoVITSProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, "modoforge_tts_gpt_sovits_runtime")
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-gpt-sovits")
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")

    req = SpeechRequest(
        model="gpt-sovits-v4",
        input="hi",
        speed=1.25,
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "reference_text": "参考",
            "reference_language": "zh",
            "speed": 0.8,
            "extra_inference_args": {"speed": 0.5, "streaming_mode": False},
        }},
    )
    session = EngineSession(
        provider_name="gpt-sovits",
        model="gpt-sovits-v4",
        device="cpu",
        load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(req))

    call = stub_provider.synthesize_calls[-1]
    assert call["speed"] == 1.25
    assert call["extra_inference_args"] == {
        "speed": 0.5,
        "streaming_mode": False,
    }
    assert "modoforge.speed" in caplog.text


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubGPTSoVITSProvider.synthesize).parameters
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
    assert provider_payload["runtime"] == "tts-gpt-sovits"
    assert provider_payload["provider"] == "gpt-sovits"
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
    assert models_payload["provider"] == "gpt-sovits"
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
    stub_provider: StubGPTSoVITSProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "gpt-sovits")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="gpt-sovits", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:gpt-sovits" in pull_lines and "[1/1] gpt-sovits" in pull_lines

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="gpt-sovits", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "gpt-sovits"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "gpt-sovits"],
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

    domain_root = tmp_path / "models" / "tts_gpt_sovits"
    cache = domain_root / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["MODELSCOPE_CACHE"] == str(cache / "modelscope")
    assert os.environ["GPT_SOVITS_PRETRAINED_DIR"] == str(domain_root / "pretrained")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
