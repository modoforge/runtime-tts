"""CLI and manifest contract tests for modoforge-tts-voxcpm-runtime."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL
from modoforge_runtime_protocol.tts import CLONE, DESIGN

from modoforge_tts_voxcpm_runtime import cli, device, param, providers, runtime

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


class StubVoxCPMProvider:
    name = "voxcpm"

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
        instructions=None,
        language=None,
        reference_audio=None,
        reference_text=None,
        prompt_audio=None,
        prompt_text=None,
        cfg_value=None,
        inference_timesteps=None,
        normalize=None,
        denoise=None,
        retry_badcase=None,
        sample_rate=None,
        extra_inference_args=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "instructions": instructions,
            "language": language,
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "prompt_audio": str(prompt_audio) if prompt_audio else None,
            "prompt_text": prompt_text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
            "normalize": normalize,
            "denoise": denoise,
            "retry_badcase": retry_badcase,
            "sample_rate": sample_rate,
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

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubVoxCPMProvider:
    stub = StubVoxCPMProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "voxcpm", lambda: stub)
    return stub


def test_synthesize_forwards_complete_voxcpm_flags(
    stub_provider: StubVoxCPMProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device, "resolve_device", lambda requested: requested)
    ref = tmp_path / "reference.wav"
    prompt = tmp_path / "prompt.wav"
    ref.write_bytes(b"ref")
    prompt.write_bytes(b"prompt")
    out = tmp_path / "out.wav"

    assert cli.main([
        "synthesize",
        "--provider", "voxcpm",
        "--model", "openbmb/VoxCPM2",
        "--device", "cuda:0",
        "--input", "hello",
        "--output", str(out),
        "--instructions", "warm",
        "--language", "English",
        "--reference-audio", str(ref),
        "--reference-text", "reference text",
        "--prompt-audio", str(prompt),
        "--prompt-text", "prompt text",
        "--cfg-value", "2.5",
        "--inference-timesteps", "12",
        "--normalize",
        "--denoise",
        "--no-retry-badcase",
        "--no-optimize",
        "--load-denoiser",
        "--sample-rate", "48000",
        "--extra-inference-args", "temperature=0.7",
    ]) == 0

    assert out.read_bytes() == b"wav"
    assert stub_provider.preload_calls == [{
        "model": "openbmb/VoxCPM2",
        "device": "cuda:0",
        "load_options": {"optimize": False, "load_denoiser": True},
    }]
    call = stub_provider.synthesize_calls[0]
    assert call["instructions"] == "warm"
    assert call["language"] == "English"
    assert call["reference_audio"] == str(ref)
    assert call["reference_text"] == "reference text"
    assert call["prompt_audio"] == str(prompt)
    assert call["prompt_text"] == "prompt text"
    assert call["cfg_value"] == 2.5
    assert call["inference_timesteps"] == 12
    assert call["normalize"] is True
    assert call["denoise"] is True
    assert call["retry_badcase"] is False
    assert call["sample_rate"] == 48000
    assert call["extra_inference_args"] == {"temperature": 0.7}


def test_synthesize_voice_and_extra_arg_rules(
    stub_provider: StubVoxCPMProvider, tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main([
            "synthesize",
            "--provider", "voxcpm",
            "--input", "hello",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "default",
        ])
    assert exit_info.value.code == 2
    assert stub_provider.synthesize_calls == []

    assert cli.main([
        "synthesize",
        "--provider", "voxcpm",
        "--input", "hello",
        "--output", str(tmp_path / "out.wav"),
        "--cfg-value", "2.0",
        "--extra-inference-args", "cfg_value=3.0",
    ]) == 20
    assert stub_provider.synthesize_calls == []

    out = tmp_path / "extra.wav"
    assert cli.main([
        "synthesize",
        "--provider", "voxcpm",
        "--input", "hello",
        "--output", str(out),
        "--extra-inference-args", "normalize=true",
    ]) == 0
    assert stub_provider.synthesize_calls[0]["normalize"] is None
    assert stub_provider.synthesize_calls[0]["extra_inference_args"] == {"normalize": True}


def test_clone_and_design_descriptors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"audio")
    artifact_dir = tmp_path / "artifacts"

    assert cli.main([
        "clone",
        "--provider", "voxcpm",
        "--model", "openbmb/VoxCPM2",
        "--reference-audio", str(audio),
        "--reference-text", "sample text",
        "--language", "Chinese",
        "--artifact-dir", str(artifact_dir),
    ]) == 0
    assert (artifact_dir / "reference.wav").read_bytes() == b"audio"
    clone_payload = json.loads(capsys.readouterr().out)
    assert clone_payload == {
        "mode": "reference-zero-shot",
        "model": "openbmb/VoxCPM2",
        "args": {
            "reference-audio": "reference.wav",
            "reference-text": "sample text",
            "prompt-audio": "reference.wav",
            "prompt-text": "sample text",
            "language": "Chinese",
        },
    }

    assert cli.main([
        "design",
        "--provider", "voxcpm",
        "--model", "openbmb/VoxCPM2",
        "--instructions", "calm narrator",
        "--language", "Auto",
        "--artifact-dir", str(tmp_path / "design-artifacts"),
    ]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "mode": "instruction-zero-shot",
        "model": "openbmb/VoxCPM2",
        "args": {"instructions": "calm narrator", "language": "Auto"},
    }


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubVoxCPMProvider.synthesize).parameters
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
    assert provider_payload["runtime"] == "tts-voxcpm"
    assert provider_payload["provider"] == "voxcpm"
    assert provider_payload["default_model"] == "openbmb/VoxCPM2"
    assert "voice_design" in provider_payload["tts_capabilities"]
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
    assert models_payload["provider"] == "voxcpm"
    families = {entry["id"]: entry["model_family"] for entry in models_payload["models"]}
    assert all(families.values())
    assert families["openbmb/VoxCPM2"] == "voxcpm.v2"
    assert families["openbmb/VoxCPM1.5"] == "voxcpm.legacy"
    declared_families = provider_payload["model_families"]
    assert set(declared_families) == set(families.values())
    assert len(declared_families) == len(set(families.values()))
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry


def test_models_download_commands(
    stub_provider: StubVoxCPMProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "voxcpm")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="voxcpm", model=default)

    assert cli.main(pull) == 0
    pull_out = capsys.readouterr().out
    assert "Model downloads" in pull_out
    assert "runtime   tts-voxcpm" in pull_out
    assert "[1/1] voxcpm" in pull_out
    assert f"model    {default}" in pull_out
    assert "status   OK ready" in pull_out

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="voxcpm", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "voxcpm"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "voxcpm"],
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

    cache = tmp_path / "models" / "tts_voxcpm" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
