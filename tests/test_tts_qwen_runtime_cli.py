"""CLI tests for the local Qwen3-TTS runtime."""

from __future__ import annotations

import json
import inspect
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtimes/tts-qwen/src"))

from modoforge_tts_qwen_runtime import cli, providers
from modoforge_tts_qwen_runtime.runtime import RUNTIME
from modoforge_tts_qwen_runtime.providers.base import TTSRuntimeProvider


class StubQwenProvider(TTSRuntimeProvider):
    name = "qwen"
    preload_calls: list[dict] = []
    synthesize_calls: list[dict] = []
    voice_prompt_calls: list[dict] = []
    model_inspections: list[dict] = []

    def synthesize(
        self, *, text, output, voice, instructions, language,
        reference_audio, reference_text, voice_file,
        sample_rate, extra_inference_args=None,
    ):
        StubQwenProvider.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "voice": voice,
            "instructions": instructions,
            "language": language,
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "voice_file": str(voice_file) if voice_file else None,
            "sample_rate": sample_rate,
            "extra_inference_args": dict(extra_inference_args or {}),
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")

    def create_voice_prompt(
        self, *, model, device, reference_audio, reference_text, x_vector_only,
        output,
    ):
        StubQwenProvider.voice_prompt_calls.append({
            "model": model,
            "device": device,
            "reference_audio": str(reference_audio),
            "reference_text": reference_text,
            "x_vector_only": x_vector_only,
            "output": str(output),
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"voice-prompt")

    def preload(self, *, model, device, load_options):
        StubQwenProvider.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def inspect_model(self, *, model, device, dtype=None, attn_implementation=None):
        kind = "voice_design"
        speakers = []
        if "CustomVoice" in model:
            kind = "custom_voice"
            speakers = ["Vivian", "Serena"]
        elif "Base" in model:
            kind = "base"
        StubQwenProvider.model_inspections.append({
            "model": model,
            "device": device,
            "dtype": dtype,
            "attn_implementation": attn_implementation,
            "kind": kind,
            "speakers": speakers,
        })
        return {"kind": kind, "speakers": speakers, "model_path": model}

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model):
        return None


def test_runtime_is_assembled_from_modular_declarations():
    package = ROOT / "runtimes/tts-qwen/src/modoforge_tts_qwen_runtime"
    assert RUNTIME.name == "tts-qwen"
    assert RUNTIME.provider_identities() == (("tts", "qwen"),)
    assert RUNTIME.model_domain == "tts_qwen"
    assert (package / "param.py").is_file()
    assert (package / "manifest.py").is_file()
    assert (package / "runtime.py").is_file()
    assert (package / "device.py").is_file()
    assert (package / "errors.py").is_file()
    assert not (package / "commands/_params.py").exists()
    assert not (package / "environment.py").exists()


def test_cli_uses_explicit_runtime_registry():
    source = (
        ROOT / "runtimes/tts-qwen/src/modoforge_tts_qwen_runtime/cli.py"
    ).read_text(encoding="utf-8")
    assert "RuntimeCLI(" in source
    assert "register_manifest_provider()" in source
    assert "register_manifest_install()" in source
    assert "register_doctor(doctor.CHECKS)" in source
    assert "register_providers_list()" in source
    assert "register_model_list(model_scan_rules(RUNTIME.models_root))" in source
    assert ".add_parser(" not in source


def test_doctor_reports_runtime_models_root(stub_provider, capsys):
    assert cli.main(["doctor"]) == 0
    assert f"models dir: {RUNTIME.models_root}" in capsys.readouterr().out


def test_runtime_device_rejects_unavailable_cuda(monkeypatch):
    from modoforge_runtime_common import device as common_device
    from modoforge_tts_qwen_runtime import device

    monkeypatch.setattr(common_device, "available_device_families", lambda: frozenset({"cpu"}))
    monkeypatch.setattr(device, "resolve_runtime_device", common_device.resolve_device)
    with pytest.raises(device.InvalidArgumentError, match="not available"):
        device.resolve_device("cuda:0")


@pytest.fixture(autouse=True)
def isolate_modoforge_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))


@pytest.fixture
def stub_provider(monkeypatch):
    from modoforge_tts_qwen_runtime import device

    monkeypatch.setitem(providers._TTS_PROVIDERS, "qwen", StubQwenProvider)
    monkeypatch.setattr(
        device,
        "resolve_runtime_device",
        lambda requested, _supported: requested or "cpu",
    )
    StubQwenProvider.preload_calls = []
    StubQwenProvider.synthesize_calls = []
    StubQwenProvider.voice_prompt_calls = []
    StubQwenProvider.model_inspections = []
    return StubQwenProvider


def test_synthesize_forwards_complete_qwen_flags(stub_provider, tmp_path):
    out = tmp_path / "out.wav"
    rc = cli.main([
        "synthesize",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "--device", "cuda:0",
        "--voice", "Vivian",
        "--input", "hello",
        "--output", str(out),
        "--instructions", "warm",
        "--language", "Chinese",
        "--dtype", "bfloat16",
        "--attn-implementation", "flash_attention_2",
        "--sample-rate", "24000",
        "--extra-inference-args", "temperature=0.7",
    ])
    assert rc == 0
    assert out.read_bytes() == b"wav"
    preload = stub_provider.preload_calls[0]
    assert preload == {
        "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "device": "cuda:0",
        "load_options": {
            "dtype": "bfloat16",
            "attn_implementation": "flash_attention_2",
        },
    }
    call = stub_provider.synthesize_calls[0]
    assert call["voice"] == "Vivian"
    assert call["instructions"] == "warm"
    assert call["language"] == "Chinese"
    assert call["sample_rate"] == 24000
    assert call["extra_inference_args"] == {"temperature": 0.7}


def test_synthesize_writes_request_audit(stub_provider, tmp_path, monkeypatch):
    modoforge_home = tmp_path / "modoforge-home"
    monkeypatch.setenv("MODOFORGE_HOME", str(modoforge_home))
    out = tmp_path / "out.wav"

    rc = cli.main([
        "synthesize",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "--device", "cuda:0",
        "--voice", "Vivian",
        "--input", "hello",
        "--output", str(out),
        "--instructions", "steady",
        "--language", "Chinese",
        "--temperature", "0.2",
        "--seed", "7",
    ])

    assert rc == 0
    audit_files = sorted((modoforge_home / "requests" / "tts-qwen").glob("*/*.json"))
    assert len(audit_files) == 1
    payload = json.loads(audit_files[0].read_text(encoding="utf-8"))
    assert payload["kind"] == "cli_synthesize"
    assert payload["runtime"] == "tts-qwen"
    assert payload["request"]["voice"] == "Vivian"
    assert payload["request"]["instructions"] == "steady"
    assert payload["items"][0]["provider_kwargs"]["language"] == "Chinese"
    assert payload["items"][0]["provider_kwargs"]["extra_inference_args"] == {
        "temperature": 0.2,
        "seed": 7,
    }


def test_qwen_provider_http_optional_args_have_defaults():
    from modoforge_tts_qwen_runtime.providers.qwen import QwenProvider

    signature = inspect.signature(QwenProvider.synthesize)
    optional_names = {
        "voice",
        "instructions",
        "language",
        "reference_audio",
        "reference_text",
        "voice_file",
        "sample_rate",
        "extra_inference_args",
    }
    missing_defaults = sorted(
        name
        for name in optional_names
        if signature.parameters[name].default is inspect.Signature.empty
    )

    assert missing_defaults == []


def test_qwen_provider_defaults_flash_attention_on_cuda(monkeypatch):
    from modoforge_tts_qwen_runtime.providers import qwen as qwen_mod

    monkeypatch.setattr(
        qwen_mod.importlib_util,
        "find_spec",
        lambda name: object() if name == "flash_attn" else None,
    )

    assert qwen_mod._effective_attn_implementation(
        device="cuda:0",
        requested=None,
    ) == "flash_attention_2"
    assert qwen_mod._effective_attn_implementation(
        device="cuda",
        requested="eager",
    ) == "eager"
    assert qwen_mod._effective_attn_implementation(
        device="cpu",
        requested=None,
    ) is None


def test_qwen_provider_does_not_default_flash_attention_when_missing(monkeypatch):
    from modoforge_tts_qwen_runtime.providers import qwen as qwen_mod

    monkeypatch.setattr(qwen_mod.importlib_util, "find_spec", lambda _name: None)

    assert qwen_mod._effective_attn_implementation(
        device="cuda:0",
        requested=None,
    ) is None


def test_qwen_provider_preload_loads_one_model_per_instance(monkeypatch):
    from modoforge_tts_qwen_runtime.providers import qwen as qwen_mod

    calls: list[dict] = []

    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            loaded = object()
            calls.append({
                "model_path": model_path,
                "kwargs": dict(kwargs),
                "loaded": loaded,
            })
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
    with pytest.raises(qwen_mod.InvalidArgumentError):
        provider._load_model(
            model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            device="cuda:0",
            dtype="bfloat16",
            attn_implementation=None,
        )


def test_qwen_provider_synthesize_batch_uses_native_custom_voice(monkeypatch, tmp_path):
    from modoforge_tts_qwen_runtime.providers import qwen as qwen_mod

    class FakeModel:
        calls: list[dict] = []

        def generate_custom_voice(self, **kwargs):
            self.calls.append(kwargs)
            return [b"wav-0", b"wav-1"], 24000

    fake_model = FakeModel()
    provider = qwen_mod.QwenProvider()

    def fake_load_model(**kwargs):
        provider._loaded_model = fake_model
        provider._loaded_model_name = kwargs["model"]
        provider._loaded_model_key = (
            kwargs["model"],
            kwargs["device"],
            kwargs["dtype"],
            kwargs["attn_implementation"],
        )
        return fake_model

    monkeypatch.setattr(provider, "_load_model", fake_load_model)
    provider.preload(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={
            "dtype": "bfloat16",
            "attn_implementation": "flash_attention_2",
        },
    )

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
    assert out0.read_bytes() == b"wav-0"
    assert out1.read_bytes() == b"wav-1"


def test_qwen_provider_synthesize_batch_groups_by_engine_options(
    monkeypatch,
    tmp_path,
):
    from modoforge_tts_qwen_runtime.providers import qwen as qwen_mod

    class FakeModel:
        calls: list[dict] = []

        def generate_custom_voice(self, **kwargs):
            self.calls.append(kwargs)
            return [f"wav-{text}".encode() for text in kwargs["text"]], 24000

    fake_model = FakeModel()
    provider = qwen_mod.QwenProvider()
    load_calls: list[dict] = []

    def fake_load_model(**kwargs):
        load_calls.append(kwargs)
        provider._loaded_model = fake_model
        provider._loaded_model_name = kwargs["model"]
        provider._loaded_model_key = (
            kwargs["model"],
            kwargs["device"],
            kwargs["dtype"],
            kwargs["attn_implementation"],
        )
        return fake_model

    monkeypatch.setattr(provider, "_load_model", fake_load_model)
    provider.preload(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={
            "dtype": "bfloat16",
            "attn_implementation": "flash_attention_2",
        },
    )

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
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "device": "cuda:0",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
    }]
    assert (tmp_path / "a.wav").read_bytes() == b"wav-a"
    assert (tmp_path / "b.wav").read_bytes() == b"wav-b"
    assert (tmp_path / "c.wav").read_bytes() == b"wav-c"


def test_synthesize_with_voice_file(stub_provider, tmp_path):
    voice_file = tmp_path / "voice.pt"
    voice_file.write_bytes(b"prompt")
    out = tmp_path / "out.wav"
    rc = cli.main([
        "synthesize",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "--input", "hi",
        "--output", str(out),
        "--voice-file", str(voice_file),
    ])
    assert rc == 0
    assert stub_provider.synthesize_calls[0]["voice_file"] == str(voice_file)


def test_clone_writes_voice_pt_and_emits_stdout_json(stub_provider, tmp_path, capsys):
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"audio")
    artifact_dir = tmp_path / "artifacts"
    rc = cli.main([
        "clone",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "--reference-audio", str(audio),
        "--language", "Chinese",
        "--x-vector-only",
        "--artifact-dir", str(artifact_dir),
    ])
    assert rc == 0
    voice_pt = artifact_dir / "voice.pt"
    assert voice_pt.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "freeze-file"
    assert payload["model"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    args = payload["args"]
    assert args["voice-file"] == "voice.pt"
    assert args["language"] == "Chinese"
    assert args["x-vector-only"] is True
    call = stub_provider.voice_prompt_calls[0]
    assert call["reference_audio"] == str(audio)
    assert call["x_vector_only"] is True


def test_design_emits_stdout_json(stub_provider, tmp_path, capsys):
    artifact_dir = tmp_path / "artifacts"
    rc = cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "--instructions", "young warm voice",
        "--language", "Auto",
        "--artifact-dir", str(artifact_dir),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "instruction-zero-shot"
    assert payload["model"] == "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign"
    args = payload["args"]
    assert args["instructions"] == "young warm voice"
    assert args["language"] == "Auto"
    assert stub_provider.synthesize_calls == []
    assert stub_provider.model_inspections[0]["kind"] == "voice_design"


def test_design_does_not_render_audio(stub_provider, tmp_path, capsys):
    artifact_dir = tmp_path / "artifacts"
    rc = cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "--instructions", "calm",
        "--artifact-dir", str(artifact_dir),
    ])
    assert rc == 0
    assert stub_provider.synthesize_calls == []
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "instruction-zero-shot"
    assert payload["args"]["instructions"] == "calm"


def test_design_custom_voice_accepts_and_outputs_voice(stub_provider, tmp_path, capsys):
    artifact_dir = tmp_path / "artifacts"
    rc = cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "--instructions", "warm and calm",
        "--voice", "Serena",
        "--artifact-dir", str(artifact_dir),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "instruction-zero-shot"
    assert payload["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    args = payload["args"]
    assert args["voice"] == "Serena"
    assert args["instructions"] == "warm and calm"
    assert stub_provider.synthesize_calls == []
    assert stub_provider.model_inspections[0]["kind"] == "custom_voice"


def test_design_custom_voice_rejects_unknown_voice(stub_provider, tmp_path):
    rc = cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "--instructions", "warm",
        "--voice", "NotARealVoice",
        "--artifact-dir", str(tmp_path / "artifacts"),
    ])
    assert rc == 20


def test_design_voice_design_rejects_voice(stub_provider, tmp_path):
    rc = cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "--instructions", "warm",
        "--voice", "Vivian",
        "--artifact-dir", str(tmp_path / "artifacts"),
    ])
    assert rc == 20


def test_design_rejects_base_model(stub_provider, tmp_path):
    rc = cli.main([
        "design",
        "--provider", "qwen",
        "--model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "--instructions", "warm",
        "--artifact-dir", str(tmp_path / "artifacts"),
    ])
    assert rc == 20
