"""CLI tests for the Fish Speech runtime surface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtimes/tts-fishspeech/src"))

from modoforge_tts_fishspeech_runtime import cli, providers  # noqa: E402
from modoforge_tts_fishspeech_runtime.providers.base import TTSRuntimeProvider  # noqa: E402


class StubFishSpeechProvider(TTSRuntimeProvider):
    name = "fishspeech"
    preload_calls: list[dict] = []
    synthesize_calls: list[dict] = []
    voices: dict[str, dict] = {}

    def synthesize(
        self, *, text, output, reference_audio, reference_text,
        engine_options=None,
    ):
        call = {
            "text": text,
            "output": str(output),
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "engine_options": dict(engine_options or {}),
        }
        StubFishSpeechProvider.synthesize_calls.append(call)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")

    def clone(self, *, reference_audio, reference_text, voice_out, model, device):
        voice_out.parent.mkdir(parents=True, exist_ok=True)
        voice_out.write_text(json.dumps({"kind": "fishspeech-zero-shot"}), encoding="utf-8")

    def health_check(self):
        return True, "stub ready"

    def preload(self, *, model, device, load_options):
        StubFishSpeechProvider.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def download_model(self, *, model, device):
        return None

    def list_reference_voices(self, *, library_dir=None):
        return list(StubFishSpeechProvider.voices.values())

    def register_reference_voice(self, *, reference_id, reference_audio, reference_text, library_dir=None):
        StubFishSpeechProvider.voices[reference_id] = {
            "id": reference_id,
            "reference_audio": str(reference_audio),
            "text": reference_text,
        }

    def delete_reference_voice(self, *, reference_id, library_dir=None):
        StubFishSpeechProvider.voices.pop(reference_id, None)


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(providers._TTS_PROVIDERS, "fishspeech", StubFishSpeechProvider)
    StubFishSpeechProvider.preload_calls = []
    StubFishSpeechProvider.synthesize_calls = []
    StubFishSpeechProvider.voices = {}
    return StubFishSpeechProvider


def _write(path: Path, content: str = "hello") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_synthesize_exposes_memory_cache_but_not_hosted_latency():
    parser = cli.build_cli().parser
    args = parser.parse_args([
        "synthesize",
        "--provider", "fishspeech",
        "--model", "fishaudio/openaudio-s1-mini",
        "--device", "cpu",
        "--input", "hello",
        "--output", "/tmp/out.wav",
        "--use-memory-cache", "on",
    ])

    assert args.use_memory_cache == "on"
    with pytest.raises(SystemExit):
        parser.parse_args([
            "synthesize",
            "--provider", "fishspeech",
            "--model", "fishaudio/openaudio-s1-mini",
            "--device", "cpu",
            "--input", "hello",
            "--output", "/tmp/out.wav",
            "--latency", "balanced",
        ])


class TestSynthesizeSegments:
    def test_segments_use_reference_ids(self, stub_provider, tmp_path):
        manifest = tmp_path / "segments.json"
        manifest.write_text(json.dumps({
            "segments": [
                {"id": "a", "text": "hello", "reference_id": "alice"},
                {"id": "b", "text": "hi", "reference_id": "bob"},
            ]
        }), encoding="utf-8")
        rc = cli.main([
            "synthesize-segments",
            "--provider", "fishspeech",
            "--model", "fishaudio/openaudio-s1-mini",
            "--device", "cpu",
            "--input-json", str(manifest),
            "--output-dir", str(tmp_path / "wavs"),
            "--output-json", str(tmp_path / "result.json"),
        ])
        assert rc == 0
        assert [c["engine_options"]["reference_id"] for c in stub_provider.synthesize_calls] == ["alice", "bob"]
