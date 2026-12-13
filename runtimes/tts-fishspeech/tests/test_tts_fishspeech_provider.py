"""Provider loading and validation tests for modoforge-tts-fishspeech-runtime."""

from __future__ import annotations

import shlex
import sys
import types
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_protocol.commands import ENVELOPE_ERROR_FLAG, MODELS_PULL

from modoforge_tts_fishspeech_runtime import cli, runtime
from modoforge_tts_fishspeech_runtime.providers import engine as engine_module
from modoforge_tts_fishspeech_runtime.providers.engine import FishSpeechProvider


def _install_fake_fishspeech_modules(
    monkeypatch: pytest.MonkeyPatch, *, is_drama3: bool,
) -> dict[str, list]:
    calls: dict[str, list] = {"queue": [], "decoder": [], "codec": [], "engine": []}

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

    def resolve_drama3_dtype(precision, _devices):
        return precision

    root = types.ModuleType("fish_speech")
    inference_engine = types.ModuleType("fish_speech.inference_engine")
    inference_engine.TTSInferenceEngine = FakeEngine
    models = types.ModuleType("fish_speech.models")
    dac = types.ModuleType("fish_speech.models.dac")
    dac_inf = types.ModuleType("fish_speech.models.dac.inference")
    dac_inf.load_model = load_decoder_model
    t2s = types.ModuleType("fish_speech.models.text2semantic")
    t2s_inf = types.ModuleType("fish_speech.models.text2semantic.inference")
    t2s_inf.launch_thread_safe_queue = launch_thread_safe_queue
    t2s_inf.load_codec_model = load_codec_model
    t2s_inf.resolve_codec_path = resolve_codec_path
    omni = types.ModuleType("fish_speech.models.text2semantic.fish_omni")
    omni_model = types.ModuleType("fish_speech.models.text2semantic.fish_omni.model")
    omni_model.is_fish_omni_checkpoint = lambda _path: is_drama3
    omni_gen = types.ModuleType("fish_speech.models.text2semantic.fish_omni.generate")
    omni_gen.resolve_drama3_devices = resolve_drama3_devices
    omni_gen.resolve_drama3_dtype = resolve_drama3_dtype

    root.inference_engine = inference_engine
    root.models = models
    models.dac = dac
    dac.inference = dac_inf
    models.text2semantic = t2s
    t2s.inference = t2s_inf
    t2s.fish_omni = omni
    omni.model = omni_model
    omni.generate = omni_gen

    for name, mod in {
        "torch": fake_torch,
        "fish_speech": root,
        "fish_speech.inference_engine": inference_engine,
        "fish_speech.models": models,
        "fish_speech.models.dac": dac,
        "fish_speech.models.dac.inference": dac_inf,
        "fish_speech.models.text2semantic": t2s,
        "fish_speech.models.text2semantic.inference": t2s_inf,
        "fish_speech.models.text2semantic.fish_omni": omni,
        "fish_speech.models.text2semantic.fish_omni.model": omni_model,
        "fish_speech.models.text2semantic.fish_omni.generate": omni_gen,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_loads_s2_pro_on_cpu_with_s2_family(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _install_fake_fishspeech_modules(monkeypatch, is_drama3=False)
    model_dir = tmp_path / "s2-pro"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "fish_qwen3_omni"}', encoding="utf-8")
    (model_dir / "codec.pth").write_bytes(b"codec")
    monkeypatch.setattr(engine_module, "fishspeech_model_dir", lambda _model: model_dir)

    provider = FishSpeechProvider()
    provider.preload(model="fishaudio/s2-pro", device="cpu", load_options={})

    assert len(calls["decoder"]) == 1
    assert calls["codec"] == []
    assert calls["queue"][0]["device"] == "cpu"
    assert calls["queue"][0]["reference_sampling"] is None
    assert calls["engine"][0]["model_family"] == "s2"


def test_loads_drama3_on_cuda_with_drama3_family_and_codec_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _install_fake_fishspeech_modules(monkeypatch, is_drama3=True)
    model_dir = tmp_path / "drama-3"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "fish_omni"}', encoding="utf-8")
    (model_dir / "codec.pth").write_bytes(b"codec")
    monkeypatch.setattr(engine_module, "fishspeech_model_dir", lambda _model: model_dir)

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


def test_drama3_rejects_cpu_and_compile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _install_fake_fishspeech_modules(monkeypatch, is_drama3=True)
    model_dir = tmp_path / "drama-3"
    model_dir.mkdir()
    (model_dir / "codec.pth").write_bytes(b"codec")
    monkeypatch.setattr(engine_module, "fishspeech_model_dir", lambda _model: model_dir)

    provider = FishSpeechProvider()
    with pytest.raises(InvalidArgumentError, match="CUDA"):
        provider.preload(model="fishaudio/drama-3", device="cpu", load_options={})
    with pytest.raises(InvalidArgumentError, match="--compile"):
        provider.preload(model="fishaudio/drama-3", device="cuda", load_options={"compile": True})


def test_s2_rejects_drama3_only_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _install_fake_fishspeech_modules(monkeypatch, is_drama3=False)
    model_dir = tmp_path / "s2-pro"
    model_dir.mkdir()
    (model_dir / "codec.pth").write_bytes(b"codec")
    monkeypatch.setattr(engine_module, "fishspeech_model_dir", lambda _model: model_dir)

    provider = FishSpeechProvider()
    with pytest.raises(InvalidArgumentError, match="--reference-sampling"):
        provider.preload(
            model="fishaudio/s2-pro",
            device="cpu",
            load_options={"reference_sampling": "ras"},
        )
    provider.preload(model="fishaudio/s2-pro", device="cpu", load_options={})
    for option, match in (
        ({"single_chunk": True}, "--single-chunk"),
        ({"epsilon_cutoff": 0.001}, "--epsilon-cutoff"),
        ({"top_k": 0}, "--top-k 0"),
    ):
        with pytest.raises(InvalidArgumentError, match=match):
            provider.synthesize(
                text="hello",
                output=tmp_path / "out.wav",
                reference_audio=None,
                reference_text=None,
                engine_options={"reference_id": "alice", **option},
            )


def test_missing_model_reports_declared_pull_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _install_fake_fishspeech_modules(monkeypatch, is_drama3=False)
    model = runtime.RUNTIME.provider_metadata("tts", "fishspeech")["default_model"]
    expected_argv = [*MODELS_PULL.argv(provider="fishspeech", model=model), ENVELOPE_ERROR_FLAG]
    requested: list[dict] = []

    class Declared:
        @staticmethod
        def argv(**values) -> list[str]:
            requested.append(values)
            return [*MODELS_PULL.argv(**values), ENVELOPE_ERROR_FLAG]

    monkeypatch.setattr(engine_module, "MODELS_PULL", Declared)
    monkeypatch.setattr(engine_module, "fishspeech_model_dir", lambda _model: tmp_path / "absent")

    with pytest.raises(InvalidArgumentError) as error:
        FishSpeechProvider().preload(model=model, device="cpu", load_options={})

    hint = str(error.value).split("`")[1]
    assert requested == [{"provider": "fishspeech", "model": model}]
    assert hint == " ".join(expected_argv)
    assert cli.build_cli().parser.parse_args(shlex.split(hint)).model == model
