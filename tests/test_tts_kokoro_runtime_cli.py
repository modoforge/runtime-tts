"""CLI tests for Kokoro multi-voice segment rendering."""

from __future__ import annotations

import json
import sys
import types
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtimes/tts-kokoro/src"))

from modoforge_tts_kokoro_runtime import cli, providers
from modoforge_tts_kokoro_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_kokoro_runtime.providers.kokoro import (
    KokoroProvider,
    _NativeKokoroEngine,
)


class StubKokoroProvider(TTSRuntimeProvider):
    name = "kokoro"
    preload_calls: list[dict] = []
    synthesize_calls: list[dict] = []
    freeze_voice_calls: list[dict] = []
    download_calls: list[dict] = []

    def synthesize(
        self, *, text, output, voice,
        language, sample_rate, speed=None,
        engine_options=None,
    ):
        call = {
            "text": text,
            "output": str(output),
            "voice": voice,
            "engine_options": dict(engine_options or {}),
        }
        StubKokoroProvider.synthesize_calls.append(call)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")

    def health_check(self):
        return True, "stub ready"

    def preload(self, *, model, device, load_options):
        StubKokoroProvider.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def download_model(self, *, model, device, progress=None):
        StubKokoroProvider.download_calls.append({
            "model": model,
            "device": device,
        })
        if progress:
            progress("stub asset: ready")
        return None

    def freeze_voice(self, *, model, device, voice, blend, output):
        call = {
            "model": model,
            "device": device,
            "voice": voice,
            "blend": blend,
            "output": str(output),
        }
        StubKokoroProvider.freeze_voice_calls.append(call)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"pt")


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(providers._TTS_PROVIDERS, "kokoro", StubKokoroProvider)
    StubKokoroProvider.preload_calls = []
    StubKokoroProvider.synthesize_calls = []
    StubKokoroProvider.freeze_voice_calls = []
    StubKokoroProvider.download_calls = []
    return StubKokoroProvider


class TestModels:
    def test_pull_defaults_single_provider_and_cpu_device(self, stub_provider, capsys):
        rc = cli.main([
            "models", "pull",
            "--model", "hexgrad/Kokoro-82M",
        ])

        assert rc == 0
        output = capsys.readouterr().out
        assert "Model downloads" in output
        assert "runtime   tts-kokoro" in output
        assert "[1/1] kokoro  device=cpu" in output
        assert "model    hexgrad/Kokoro-82M" in output
        assert "detail   stub asset: ready" in output
        assert "status   OK native torch checkpoint ready" in output
        assert stub_provider.download_calls == [{
            "model": "hexgrad/Kokoro-82M",
            "device": "cpu",
        }]


class TestNativeProviderBoundary:
    def test_zh_pipeline_receives_english_callable(self, monkeypatch, tmp_path):
        created: list[dict] = []

        class FakeKPipeline:
            def __init__(self, **kwargs):
                created.append(kwargs)

        class FakeEspeakG2P:
            def __init__(self, language):
                self.language = language

            def __call__(self, text):
                return f"EN:{text}", None

        fake_kokoro = types.ModuleType("kokoro")
        fake_kokoro.KPipeline = FakeKPipeline
        fake_misaki = types.ModuleType("misaki")
        fake_espeak = types.ModuleType("misaki.espeak")
        fake_espeak.EspeakG2P = FakeEspeakG2P
        fake_jieba = types.ModuleType("jieba")
        fake_jieba.setLogLevel = lambda _level: None
        monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)
        monkeypatch.setitem(sys.modules, "misaki", fake_misaki)
        monkeypatch.setitem(sys.modules, "misaki.espeak", fake_espeak)
        monkeypatch.setitem(sys.modules, "jieba", fake_jieba)

        engine = _NativeKokoroEngine(
            repo_id="hexgrad/Kokoro-82M-v1.1-zh",
            model=object(),
            voices_dir=tmp_path,
        )

        pipeline = KokoroProvider._pipeline_for(engine, lang_code="z")

        assert isinstance(pipeline, FakeKPipeline)
        assert created[0]["lang_code"] == "z"
        assert created[0]["en_callable"]("Hello") == "EN:Hello"

    def test_load_engine_filters_known_upstream_warnings(self, monkeypatch, tmp_path):
        class FakeKModel:
            def __init__(self, **_kwargs):
                warnings.warn(
                    "dropout option adds dropout after all but last recurrent layer, "
                    "so non-zero dropout expects num_layers greater than 1, "
                    "but got dropout=0.2 and num_layers=1",
                    UserWarning,
                    stacklevel=2,
                )
                warnings.warn(
                    "`torch.nn.utils.weight_norm` is deprecated in favor of "
                    "`torch.nn.utils.parametrizations.weight_norm`.",
                    FutureWarning,
                    stacklevel=2,
                )

            def to(self, _device):
                return self

            def eval(self):
                return self

        fake_kokoro = types.ModuleType("kokoro")
        fake_kokoro.KModel = FakeKModel
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.backends = types.SimpleNamespace(mps=None)
        monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            engine = KokoroProvider._load_engine(
                model_id="hexgrad/Kokoro-82M-v1.1-zh",
                model_path=tmp_path / "model.pth",
                config_path=tmp_path / "config.json",
                voices_dir=tmp_path / "voices",
                device="cpu",
            )

        assert isinstance(engine.model, FakeKModel)
        assert caught == []


class TestSynthesizeSegments:
    def test_segments_use_native_voice_selectors(self, stub_provider, tmp_path):
        voice_file = tmp_path / "voice.pt"
        voice_file.write_bytes(b"pt")
        manifest = tmp_path / "segments.json"
        manifest.write_text(json.dumps({
            "segments": [
                {"id": "preset", "text": "hello", "voice": "af_bella"},
                {"id": "blend", "text": "hi", "blend": "af_bella=0.6,am_michael=0.4"},
                {"id": "file", "text": "yo", "voice_file": str(voice_file)},
            ]
        }), encoding="utf-8")
        rc = cli.main([
            "synthesize-segments",
            "--provider", "kokoro",
            "--model", "hexgrad/Kokoro-82M",
            "--device", "cpu",
            "--input-json", str(manifest),
            "--output-dir", str(tmp_path / "wavs"),
            "--output-json", str(tmp_path / "result.json"),
        ])
        assert rc == 0
        calls = stub_provider.synthesize_calls
        assert calls[0]["voice"] == "af_bella"
        assert calls[1]["engine_options"]["blend"] == "af_bella=0.6,am_michael=0.4"
        assert calls[2]["engine_options"]["voice_file"] == str(voice_file)


class TestDesign:
    def test_design_freezes_voice_file(self, stub_provider, tmp_path, capsys):
        artifact_dir = tmp_path / "artifacts"
        rc = cli.main([
            "design",
            "--provider", "kokoro",
            "--model", "hexgrad/Kokoro-82M",
            "--device", "cpu",
            "--voice", "af_bella",
            "--language", "en-us",
            "--artifact-dir", str(artifact_dir),
        ])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["mode"] == "freeze-file"
        assert payload["model"] == "hexgrad/Kokoro-82M"
        assert payload["args"] == {
            "voice-file": "voice.pt",
            "language": "en-us",
        }
        assert (artifact_dir / "voice.pt").read_bytes() == b"pt"
        assert stub_provider.freeze_voice_calls == [{
            "model": "hexgrad/Kokoro-82M",
            "device": "cpu",
            "voice": "af_bella",
            "blend": None,
            "output": str(artifact_dir / "voice.pt"),
        }]

    def test_clone_subcommand_is_removed(self):
        with pytest.raises(SystemExit):
            cli.main(["clone"])
