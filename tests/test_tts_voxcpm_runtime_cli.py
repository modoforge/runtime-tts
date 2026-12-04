"""CLI tests for the local VoxCPM TTS runtime."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtimes/tts-voxcpm/src"))

from modoforge_tts_voxcpm_runtime import cli, providers  # noqa: E402
from modoforge_tts_voxcpm_runtime.providers.base import TTSRuntimeProvider  # noqa: E402


class StubVoxCPMProvider(TTSRuntimeProvider):
    name = "voxcpm"
    preload_calls: list[dict] = []
    synthesize_calls: list[dict] = []
    model_inspections: list[dict] = []
    downloaded_models: list[str] = []

    def synthesize(
        self,
        *,
        text,
        output,
        instructions,
        language,
        reference_audio,
        reference_text,
        prompt_audio,
        prompt_text,
        cfg_value,
        inference_timesteps,
        normalize,
        denoise,
        retry_badcase,
        sample_rate,
        extra_inference_args=None,
    ):
        StubVoxCPMProvider.synthesize_calls.append({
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
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")

    def inspect_model(self, *, model, device, dtype=None, attn_implementation=None):
        StubVoxCPMProvider.model_inspections.append({
            "model": model,
            "device": device,
            "dtype": dtype,
            "attn_implementation": attn_implementation,
        })
        return {"kind": "voxcpm", "speakers": ["default"], "model_path": model}

    def preload(self, *, model, device, load_options):
        StubVoxCPMProvider.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model):
        StubVoxCPMProvider.downloaded_models.append(model)


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(providers._TTS_PROVIDERS, "voxcpm", StubVoxCPMProvider)
    StubVoxCPMProvider.preload_calls = []
    StubVoxCPMProvider.synthesize_calls = []
    StubVoxCPMProvider.model_inspections = []
    StubVoxCPMProvider.downloaded_models = []
    return StubVoxCPMProvider


def test_synthesize_forwards_complete_voxcpm_flags(stub_provider, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "modoforge_tts_voxcpm_runtime.device.resolve_device",
        lambda requested: requested,
    )
    ref = tmp_path / "reference.wav"
    prompt = tmp_path / "prompt.wav"
    ref.write_bytes(b"ref")
    prompt.write_bytes(b"prompt")
    out = tmp_path / "out.wav"

    rc = cli.main([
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
    ])

    assert rc == 0
    assert out.read_bytes() == b"wav"
    assert stub_provider.preload_calls[0] == {
        "model": "openbmb/VoxCPM2",
        "device": "cuda:0",
        "load_options": {"optimize": False, "load_denoiser": True},
    }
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


def test_synthesize_does_not_accept_voice_flag(stub_provider, tmp_path):
    with pytest.raises(SystemExit):
        cli.main([
            "synthesize",
            "--provider", "voxcpm",
            "--input", "hello",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "default",
        ])

    assert stub_provider.synthesize_calls == []


def test_synthesize_rejects_extra_arg_conflict(stub_provider, tmp_path):
    rc = cli.main([
        "synthesize",
        "--provider", "voxcpm",
        "--input", "hello",
        "--output", str(tmp_path / "out.wav"),
        "--cfg-value", "2.0",
        "--extra-inference-args", "cfg_value=3.0",
    ])

    assert rc == 20
    assert stub_provider.synthesize_calls == []


def test_synthesize_allows_extra_arg_without_promoted_flag(stub_provider, tmp_path):
    out = tmp_path / "out.wav"

    rc = cli.main([
        "synthesize",
        "--provider", "voxcpm",
        "--input", "hello",
        "--output", str(out),
        "--extra-inference-args", "normalize=true",
    ])

    assert rc == 0
    call = stub_provider.synthesize_calls[0]
    assert call["normalize"] is None
    assert call["extra_inference_args"] == {"normalize": True}


def test_clone_emits_reference_descriptor(stub_provider, tmp_path, capsys):
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"audio")
    artifact_dir = tmp_path / "artifacts"

    rc = cli.main([
        "clone",
        "--provider", "voxcpm",
        "--model", "openbmb/VoxCPM2",
        "--reference-audio", str(audio),
        "--reference-text", "sample text",
        "--language", "Chinese",
        "--artifact-dir", str(artifact_dir),
    ])

    assert rc == 0
    copied = artifact_dir / "reference.wav"
    assert copied.read_bytes() == b"audio"
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "reference-zero-shot"
    assert payload["model"] == "openbmb/VoxCPM2"
    args = payload["args"]
    assert args["reference-audio"] == "reference.wav"
    assert args["reference-text"] == "sample text"
    assert args["prompt-audio"] == "reference.wav"
    assert args["prompt-text"] == "sample text"
    assert args["language"] == "Chinese"
    assert "reference_audio" not in args
    assert "reference_text" not in args
    assert "prompt_audio" not in args
    assert "prompt_text" not in args


def test_design_emits_instruction_descriptor(stub_provider, tmp_path, capsys):
    rc = cli.main([
        "design",
        "--provider", "voxcpm",
        "--model", "openbmb/VoxCPM2",
        "--instructions", "calm narrator",
        "--language", "Auto",
        "--artifact-dir", str(tmp_path / "artifacts"),
    ])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "instruction-zero-shot"
    assert payload["model"] == "openbmb/VoxCPM2"
    assert payload["args"] == {
        "instructions": "calm narrator",
        "language": "Auto",
    }
    assert stub_provider.synthesize_calls == []


def test_manifest_exposes_voxcpm_provider(stub_provider, capsys):
    rc = cli.main(["manifest", "provider", "--provider", "voxcpm"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "tts-voxcpm"
    assert payload["provider"] == "voxcpm"
    assert payload["default_model"] == "openbmb/VoxCPM2"
    assert "voice_design" in payload["tts_capabilities"]
    assert "parameters" not in payload


def test_models_prefetch_uses_default_model(stub_provider, capsys):
    rc = cli.main(["models", "prefetch", "--provider", "voxcpm"])

    assert rc == 0
    assert StubVoxCPMProvider.downloaded_models == ["openbmb/VoxCPM2"]
    output = capsys.readouterr().out
    assert "Model downloads" in output
    assert "runtime   tts-voxcpm" in output
    assert "[1/1] voxcpm" in output
    assert "model    openbmb/VoxCPM2" in output
    assert "status   OK local model ready" in output
