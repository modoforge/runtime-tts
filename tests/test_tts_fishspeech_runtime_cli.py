"""CLI and Fish Speech 3.0 provider tests for the Fish Speech runtime surface."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtimes/tts-fishspeech/src"))

from modoforge_runtime_common.errors import InvalidArgumentError  # noqa: E402
from modoforge_tts_fishspeech_runtime import cli, providers  # noqa: E402
from modoforge_tts_fishspeech_runtime.providers.engine import (  # noqa: E402
    FishSpeechProvider,
)


class StubFishSpeechProvider:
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

    def download_model(self, *, model):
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


def test_synthesize_exposes_memory_cache_and_v3_knobs_but_not_hosted_latency():
    parser = cli.build_cli().parser
    args = parser.parse_args([
        "synthesize",
        "--provider", "fishspeech",
        "--model", "fishaudio/drama-3",
        "--device", "cuda",
        "--input", "hello",
        "--output", "/tmp/out.wav",
        "--use-memory-cache", "on",
        "--top-k", "30",
        "--single-chunk",
        "--epsilon-cutoff", "0.001",
        "--reference-sampling", "ras",
    ])

    assert args.use_memory_cache == "on"
    assert args.top_k == 30
    assert args.single_chunk is True
    assert args.epsilon_cutoff == pytest.approx(0.001)
    assert args.reference_sampling == "ras"
    with pytest.raises(SystemExit):
        parser.parse_args([
            "synthesize",
            "--provider", "fishspeech",
            "--model", "fishaudio/s2-pro",
            "--device", "cpu",
            "--input", "hello",
            "--output", "/tmp/out.wav",
            "--latency", "balanced",
        ])


def test_synthesize_routes_reference_sampling_to_load_options(stub_provider, tmp_path):
    out = tmp_path / "out.wav"
    rc = cli.main([
        "synthesize",
        "--provider", "fishspeech",
        "--model", "fishaudio/drama-3",
        "--device", "cpu",
        "--input", "hello world",
        "--output", str(out),
        "--reference-id", "alice",
        "--reference-sampling", "ras",
        "--top-k", "0",
        "--single-chunk",
        "--epsilon-cutoff", "0.001",
    ])
    assert rc == 0
    assert stub_provider.preload_calls == [{
        "model": "fishaudio/drama-3",
        "device": "cpu",
        "load_options": {
            "decoder_config_name": "modded_dac_vq",
            "reference_sampling": "ras",
        },
    }]
    assert stub_provider.synthesize_calls[0]["engine_options"] == {
        "reference_id": "alice",
        "top_k": 0,
        "single_chunk": True,
        "epsilon_cutoff": pytest.approx(0.001),
    }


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
            "--model", "fishaudio/s2-pro",
            "--device", "cpu",
            "--input-json", str(manifest),
            "--output-dir", str(tmp_path / "wavs"),
            "--output-json", str(tmp_path / "result.json"),
        ])
        assert rc == 0
        assert [c["engine_options"]["reference_id"] for c in stub_provider.synthesize_calls] == ["alice", "bob"]


def _install_fake_fishspeech_3(monkeypatch, *, is_drama3: bool):
    calls: dict[str, list] = {
        "queue": [],
        "decoder": [],
        "codec": [],
        "engine": [],
    }

    fake_torch = types.ModuleType("torch")
    fake_torch.half = "fp16"
    fake_torch.bfloat16 = "bf16"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    fake_torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )

    class FakeDecoder:
        sample_rate = 44100

    class FakeEngine:
        def __init__(self, **kwargs):
            calls["engine"].append(kwargs)

    def launch_thread_safe_queue(**kwargs):
        calls["queue"].append(kwargs)
        return "queue"

    def load_decoder_model(**kwargs):
        calls["decoder"].append(kwargs)
        return FakeDecoder()

    def load_codec_model(checkpoint_path, device, precision):
        calls["codec"].append({
            "checkpoint_path": checkpoint_path,
            "device": device,
            "precision": precision,
        })
        return FakeDecoder()

    def resolve_codec_path(checkpoint_path):
        return Path(checkpoint_path) / "codec.pth"

    def resolve_drama3_devices(device):
        return (["cuda:0"], "cuda:1") if device == "cuda" else ([device], device)

    def resolve_drama3_dtype(precision, devices):
        return precision

    modules = {
        "torch": fake_torch,
        "fish_speech": types.ModuleType("fish_speech"),
        "fish_speech.inference_engine": types.SimpleNamespace(TTSInferenceEngine=FakeEngine),
        "fish_speech.models": types.ModuleType("fish_speech.models"),
        "fish_speech.models.dac": types.ModuleType("fish_speech.models.dac"),
        "fish_speech.models.dac.inference": types.SimpleNamespace(load_model=load_decoder_model),
        "fish_speech.models.text2semantic": types.ModuleType("fish_speech.models.text2semantic"),
        "fish_speech.models.text2semantic.inference": types.SimpleNamespace(
            launch_thread_safe_queue=launch_thread_safe_queue,
            load_codec_model=load_codec_model,
            resolve_codec_path=resolve_codec_path,
        ),
        "fish_speech.models.text2semantic.fish_omni": types.ModuleType("fish_speech.models.text2semantic.fish_omni"),
        "fish_speech.models.text2semantic.fish_omni.model": types.SimpleNamespace(
            is_fish_omni_checkpoint=lambda _path: is_drama3,
        ),
        "fish_speech.models.text2semantic.fish_omni.generate": types.SimpleNamespace(
            resolve_drama3_devices=resolve_drama3_devices,
            resolve_drama3_dtype=resolve_drama3_dtype,
        ),
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


class TestFishSpeech3ProviderLoading:
    def test_loads_s2_pro_on_cpu_with_s2_family(self, monkeypatch, tmp_path):
        calls = _install_fake_fishspeech_3(monkeypatch, is_drama3=False)
        model_dir = tmp_path / "s2-pro"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "fish_qwen3_omni"}', encoding="utf-8")
        (model_dir / "codec.pth").write_bytes(b"codec")
        monkeypatch.setattr(
            "modoforge_tts_fishspeech_runtime.providers.engine.fishspeech_model_dir",
            lambda _model: model_dir,
        )

        provider = FishSpeechProvider()
        provider.preload(model="fishaudio/s2-pro", device="cpu", load_options={})

        assert len(calls["decoder"]) == 1
        assert calls["codec"] == []
        assert calls["queue"][0]["device"] == "cpu"
        assert calls["queue"][0]["reference_sampling"] is None
        assert calls["engine"][0]["model_family"] == "s2"

    def test_loads_drama3_on_cuda_with_drama3_family_and_codec_loader(self, monkeypatch, tmp_path):
        calls = _install_fake_fishspeech_3(monkeypatch, is_drama3=True)
        model_dir = tmp_path / "drama-3"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "fish_omni"}', encoding="utf-8")
        (model_dir / "codec.pth").write_bytes(b"codec")
        monkeypatch.setattr(
            "modoforge_tts_fishspeech_runtime.providers.engine.fishspeech_model_dir",
            lambda _model: model_dir,
        )

        provider = FishSpeechProvider()
        provider.preload(
            model="fishaudio/drama-3",
            device="cuda",
            load_options={"reference_sampling": "ras"},
        )

        assert calls["decoder"] == []
        assert calls["codec"][0]["device"] == "cuda:1"
        assert calls["queue"][0]["device"] == "cuda"
        assert calls["queue"][0]["reference_sampling"] == "ras"
        assert calls["engine"][0]["model_family"] == "drama3"

    def test_drama3_rejects_cpu_and_compile(self, monkeypatch, tmp_path):
        _install_fake_fishspeech_3(monkeypatch, is_drama3=True)
        model_dir = tmp_path / "drama-3"
        model_dir.mkdir()
        (model_dir / "codec.pth").write_bytes(b"codec")
        monkeypatch.setattr(
            "modoforge_tts_fishspeech_runtime.providers.engine.fishspeech_model_dir",
            lambda _model: model_dir,
        )

        provider = FishSpeechProvider()
        with pytest.raises(InvalidArgumentError, match="CUDA"):
            provider.preload(model="fishaudio/drama-3", device="cpu", load_options={})
        with pytest.raises(InvalidArgumentError, match="--compile"):
            provider.preload(model="fishaudio/drama-3", device="cuda", load_options={"compile": True})

    def test_s2_rejects_drama3_only_options(self, monkeypatch, tmp_path):
        _install_fake_fishspeech_3(monkeypatch, is_drama3=False)
        model_dir = tmp_path / "s2-pro"
        model_dir.mkdir()
        (model_dir / "codec.pth").write_bytes(b"codec")
        monkeypatch.setattr(
            "modoforge_tts_fishspeech_runtime.providers.engine.fishspeech_model_dir",
            lambda _model: model_dir,
        )

        provider = FishSpeechProvider()
        with pytest.raises(InvalidArgumentError, match="--reference-sampling"):
            provider.preload(
                model="fishaudio/s2-pro",
                device="cpu",
                load_options={"reference_sampling": "ras"},
            )
        provider.preload(model="fishaudio/s2-pro", device="cpu", load_options={})
        with pytest.raises(InvalidArgumentError, match="--single-chunk"):
            provider.synthesize(
                text="hello",
                output=tmp_path / "out.wav",
                reference_audio=None,
                reference_text=None,
                engine_options={"reference_id": "alice", "single_chunk": True},
            )
        with pytest.raises(InvalidArgumentError, match="--epsilon-cutoff"):
            provider.synthesize(
                text="hello",
                output=tmp_path / "out.wav",
                reference_audio=None,
                reference_text=None,
                engine_options={"reference_id": "alice", "epsilon_cutoff": 0.001},
            )
        with pytest.raises(InvalidArgumentError, match="--top-k 0"):
            provider.synthesize(
                text="hello",
                output=tmp_path / "out.wav",
                reference_audio=None,
                reference_text=None,
                engine_options={"reference_id": "alice", "top_k": 0},
            )
