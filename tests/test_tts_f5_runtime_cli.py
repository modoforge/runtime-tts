"""CLI surface tests for the canonical F5-TTS runtime."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = str(ROOT / "runtimes/tts-f5/src")
sys.path.insert(0, RUNTIME_SRC)

from modoforge_tts_f5_runtime import cli, providers  # noqa: E402

sys.path.remove(RUNTIME_SRC)


class StubF5Provider:
    preload_call: dict | None = None
    synthesize_call: dict | None = None

    def preload(self, *, model, device, load_options):
        StubF5Provider.preload_call = {
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        }

    def synthesize(self, *, output, **kwargs):
        StubF5Provider.synthesize_call = {
            "output": str(output),
            **kwargs,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(providers._TTS_PROVIDERS, "f5-tts", StubF5Provider)
    StubF5Provider.preload_call = None
    StubF5Provider.synthesize_call = None
    return StubF5Provider


def test_synthesize_preserves_load_and_inference_options(stub_provider, tmp_path):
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

    assert stub_provider.preload_call == {
        "model": "F5TTS_v1_Base",
        "device": "cpu",
        "load_options": {
            "ckpt_file": "hf://SWivid/F5-TTS/F5TTS_v1_Base/model.safetensors",
            "ode_method": "euler",
        },
    }
    assert stub_provider.synthesize_call["engine_options"] == {
        "nfe_step": 40,
        "sway_sampling_coef": -1.0,
    }
    assert output.is_file()


def test_clone_descriptor_shape(tmp_path, capsys):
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

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "mode": "reference-zero-shot",
        "model": "F5TTS_v1_Base",
        "args": {
            "reference-audio": "reference.wav",
            "reference-text": "reference transcript",
        },
    }
