"""Provider unit tests for modoforge-tts-qwen-runtime."""

from __future__ import annotations

import inspect
import shlex
import sys
import types
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_protocol.commands import ENVELOPE_ERROR_FLAG, MODELS_PULL

from modoforge_tts_qwen_runtime import cli, runtime
from modoforge_tts_qwen_runtime.providers import qwen as qwen_mod


def _preload_fake_model(
    monkeypatch: pytest.MonkeyPatch,
    fake_model: object,
    *,
    load_calls: list[dict] | None = None,
) -> qwen_mod.QwenProvider:
    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            if load_calls is not None:
                load_calls.append({"model_path": model_path, "kwargs": dict(kwargs)})
            return fake_model

    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = FakeQwen3TTSModel
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "torch.bfloat16"
    fake_torch.float16 = "torch.float16"
    fake_torch.float32 = "torch.float32"
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    provider = qwen_mod.QwenProvider()
    provider.preload(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={"dtype": "bfloat16", "attn_implementation": "flash_attention_2"},
    )
    return provider


def test_optional_args_have_defaults() -> None:
    signature = inspect.signature(qwen_mod.QwenProvider.synthesize)
    optional_names = (
        "voice",
        "instructions",
        "language",
        "reference_audio",
        "reference_text",
        "voice_file",
        "sample_rate",
        "extra_inference_args",
    )
    missing = [
        name for name in optional_names
        if signature.parameters[name].default is inspect.Signature.empty
    ]
    assert missing == []


def test_effective_attn_implementation_defaults_flash_attention_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen_mod.importlib_util,
        "find_spec",
        lambda name: object() if name == "flash_attn" else None,
    )
    assert qwen_mod._effective_attn_implementation(device="cuda:0", requested=None) == "flash_attention_2"
    assert qwen_mod._effective_attn_implementation(device="cuda", requested="eager") == "eager"
    assert qwen_mod._effective_attn_implementation(device="cpu", requested=None) is None

    monkeypatch.setattr(qwen_mod.importlib_util, "find_spec", lambda _name: None)
    assert qwen_mod._effective_attn_implementation(device="cuda:0", requested=None) is None


def test_preload_loads_one_model_per_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            loaded = object()
            calls.append({"model_path": model_path, "kwargs": dict(kwargs), "loaded": loaded})
            return loaded

    fake_qwen_tts = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = FakeQwen3TTSModel
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "torch.bfloat16"
    fake_torch.float16 = "torch.float16"
    fake_torch.float32 = "torch.float32"
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(qwen_mod.importlib_util, "find_spec", lambda _name: None)

    provider = qwen_mod.QwenProvider()
    provider.preload(
        model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device="cuda:0",
        load_options={"dtype": "bfloat16"},
    )
    loaded = provider._load_model(
        model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation=None,
    )

    assert loaded is calls[0]["loaded"]
    assert calls == [{
        "model_path": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "kwargs": {"device_map": "cuda:0", "dtype": "torch.bfloat16"},
        "loaded": calls[0]["loaded"],
    }]
    with pytest.raises(InvalidArgumentError):
        provider._load_model(
            model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            device="cuda:0",
            dtype="bfloat16",
            attn_implementation=None,
        )


def test_synthesize_batch_uses_native_custom_voice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def generate_custom_voice(self, **kwargs):
            self.calls.append(kwargs)
            return [b"wav-0", b"wav-1"], 24000

    fake_model = FakeModel()
    provider = _preload_fake_model(monkeypatch, fake_model)
    written: list[tuple[str, bytes, int]] = []

    def fake_write_audio(path, wav, sample_rate):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(wav)
        written.append((str(path), wav, sample_rate))

    monkeypatch.setattr(qwen_mod, "_write_audio", fake_write_audio)
    out0 = tmp_path / "0.wav"
    out1 = tmp_path / "1.wav"

    provider.synthesize_batch(items=[
        {
            "text": "其实我真的有发现。",
            "output": out0,
            "voice": "Vivian",
            "instructions": "用特别愤怒的语气说",
            "language": "Chinese",
            "reference_audio": None,
            "reference_text": None,
            "voice_file": None,
            "sample_rate": None,
            "extra_inference_args": {"temperature": 0.7},
        },
        {
            "text": "She said she would be here by noon.",
            "output": out1,
            "voice": "Ryan",
            "instructions": "Very happy.",
            "language": "English",
            "reference_audio": None,
            "reference_text": None,
            "voice_file": None,
            "sample_rate": 22050,
            "extra_inference_args": {"temperature": 0.7},
        },
    ])

    assert fake_model.calls == [{
        "text": ["其实我真的有发现。", "She said she would be here by noon."],
        "language": ["Chinese", "English"],
        "speaker": ["Vivian", "Ryan"],
        "instruct": ["用特别愤怒的语气说", "Very happy."],
        "temperature": 0.7,
    }]
    assert written == [(str(out0), b"wav-0", 24000), (str(out1), b"wav-1", 22050)]


def test_synthesize_batch_groups_by_engine_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def generate_custom_voice(self, **kwargs):
            self.calls.append(kwargs)
            return [f"wav-{text}".encode() for text in kwargs["text"]], 24000

    fake_model = FakeModel()
    load_calls: list[dict] = []
    provider = _preload_fake_model(monkeypatch, fake_model, load_calls=load_calls)
    monkeypatch.setattr(
        qwen_mod,
        "_write_audio",
        lambda path, wav, _sample_rate: Path(path).write_bytes(wav),
    )

    provider.synthesize_batch(items=[
        {
            "text": "a",
            "output": tmp_path / "a.wav",
            "voice": "Vivian",
            "instructions": "angry",
            "language": "Chinese",
            "reference_audio": None,
            "voice_file": None,
            "sample_rate": None,
            "extra_inference_args": {"temperature": 0.7},
        },
        {
            "text": "b",
            "output": tmp_path / "b.wav",
            "voice": "Ryan",
            "instructions": "happy",
            "language": "English",
            "reference_audio": None,
            "voice_file": None,
            "sample_rate": None,
            "extra_inference_args": {"temperature": 0.9},
        },
        {
            "text": "c",
            "output": tmp_path / "c.wav",
            "voice": "Vivian",
            "instructions": "calm",
            "language": "Chinese",
            "reference_audio": None,
            "voice_file": None,
            "sample_rate": None,
            "extra_inference_args": {"temperature": 0.7},
        },
    ])

    assert fake_model.calls == [
        {
            "text": ["a", "c"],
            "language": ["Chinese", "Chinese"],
            "speaker": ["Vivian", "Vivian"],
            "instruct": ["angry", "calm"],
            "temperature": 0.7,
        },
        {
            "text": ["b"],
            "language": ["English"],
            "speaker": ["Ryan"],
            "instruct": ["happy"],
            "temperature": 0.9,
        },
    ]
    assert load_calls == [{
        "model_path": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "kwargs": {
            "device_map": "cuda:0",
            "dtype": "torch.bfloat16",
            "attn_implementation": "flash_attention_2",
        },
    }]
    assert (tmp_path / "a.wav").read_bytes() == b"wav-a"
    assert (tmp_path / "b.wav").read_bytes() == b"wav-b"
    assert (tmp_path / "c.wav").read_bytes() == b"wav-c"


def test_missing_model_reports_declared_pull_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    model = runtime.RUNTIME.provider_metadata("tts", "qwen")["default_model"]
    expected_argv = [*MODELS_PULL.argv(provider="qwen", model=model), ENVELOPE_ERROR_FLAG]
    requested: list[dict] = []

    class Declared:
        @staticmethod
        def argv(**values) -> list[str]:
            requested.append(values)
            return [*MODELS_PULL.argv(**values), ENVELOPE_ERROR_FLAG]

    monkeypatch.setattr(qwen_mod, "MODELS_PULL", Declared)
    monkeypatch.setattr(qwen_mod, "qwen_model_dir", lambda _model: tmp_path / "absent")

    with pytest.raises(InvalidArgumentError) as error:
        qwen_mod.QwenProvider().inspect_model(model=model, device="cpu")

    hint = str(error.value).split("`")[1]
    assert requested == [{"provider": "qwen", "model": model}]
    assert hint == " ".join(expected_argv)
    assert cli.build_cli().parser.parse_args(shlex.split(hint)).model == model
