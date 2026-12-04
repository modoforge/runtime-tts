"""CLI contract tests for the canonical IndexTTS runtime."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtimes/tts-indextts/src"))

from modoforge_tts_indextts_runtime import cli, providers  # noqa: E402
from modoforge_tts_indextts_runtime.providers.base import TTSRuntimeProvider  # noqa: E402


class StubIndexTTSProvider(TTSRuntimeProvider):
    name = "indextts"
    preload_calls: list[dict] = []
    synthesize_calls: list[dict] = []

    def preload(self, *, model, device, load_options):
        self.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def synthesize(
        self, *, text, output, reference_audio, emotion, engine_options=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "reference_audio": str(reference_audio) if reference_audio else None,
            "emotion": emotion,
            "engine_options": dict(engine_options or {}),
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model, device):
        return None


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(providers._TTS_PROVIDERS, "indextts", StubIndexTTSProvider)
    StubIndexTTSProvider.preload_calls = []
    StubIndexTTSProvider.synthesize_calls = []
    return StubIndexTTSProvider


def test_synthesize_forwards_load_and_generation_options(stub_provider, tmp_path):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"ref")
    output = tmp_path / "output.wav"

    rc = cli.main([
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
    ])

    assert rc == 0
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


def test_clone_emits_relative_reference_descriptor(stub_provider, tmp_path, capsys):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"ref")
    artifact_dir = tmp_path / "artifacts"

    rc = cli.main([
        "clone",
        "--provider", "indextts",
        "--model", "IndexTeam/IndexTTS-1.5",
        "--device", "cpu",
        "--reference-audio", str(reference),
        "--artifact-dir", str(artifact_dir),
    ])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "mode": "reference-zero-shot",
        "model": "IndexTeam/IndexTTS-1.5",
        "args": {"reference-audio": "reference.wav"},
    }
    assert (artifact_dir / "reference.wav").read_bytes() == b"ref"


def test_manifest_excludes_parameter_catalogue(stub_provider, capsys):
    rc = cli.main(["manifest", "provider", "--provider", "indextts"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "tts-indextts"
    assert payload["default_model"] == "IndexTeam/IndexTTS-1.5"
    assert "parameters" not in payload
