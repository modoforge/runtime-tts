"""End-to-end test: synthesizer payload → server PARAMS resolution → provider.

Verifies that the wire format produced by ``BaseHttpSynthesizer`` is
correctly resolved by ``EngineSession`` and ``modoforge_runtime_common``
against each runtime's ``PARAMS`` registry, all the way down to the kwargs
passed to ``provider.synthesize``.

The wire format is the unified single-envelope protocol described in
:mod:`modoforge_runtime_common.request`: every runtime-facing key
lives flat under ``extra_body.modoforge``; provider-passthrough keys
live in the dedicated ``extra_body.modoforge.extra_inference_args``
sub-dict.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import sys
import types
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

import pytest
from pydantic import ValidationError


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runtime_common_path(monkeypatch, tmp_path):
    """Make the canonical runtime common packages importable."""
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))
    sources = (REPO_ROOT / "runtime-common" / "src",)
    for src in sources:
        sys.path.insert(0, str(src))
    yield
    for src in sources:
        if str(src) in sys.path:
            sys.path.remove(str(src))


def _wire_runtime(monkeypatch, runtime_dir: str, provider_class):
    """Install a fake runtime package whose providers/PARAMS the server can find."""
    runtime_src = REPO_ROOT / "runtimes" / runtime_dir / "src"
    if str(runtime_src) not in sys.path:
        sys.path.append(str(runtime_src))
    pkg_name = f"modoforge_{runtime_dir.replace('-', '_')}_runtime"
    if runtime_dir in {
        "tts-chatterbox", "tts-cosyvoice", "tts-f5", "tts-fishspeech",
        "tts-gpt-sovits", "tts-indextts", "tts-kokoro", "tts-qwen", "tts-voxcpm",
    }:
        real_params = importlib.import_module(f"{pkg_name}.param")
    else:
        params_path = runtime_src / pkg_name / "commands" / "_params.py"
        source = params_path.read_text(encoding="utf-8")
        spec = spec_from_file_location(
            f"_test_{pkg_name}_params",
            params_path,
        )
        assert spec is not None and spec.loader is not None
        real_params = module_from_spec(spec)
        exec(compile(source, params_path, "exec"), real_params.__dict__)

    fake_root = "fake_runtime_pkg"
    fake_pkg = types.ModuleType(fake_root)
    fake_providers = types.ModuleType(f"{fake_root}.providers")
    fake_providers.get_tts_provider = lambda _name: provider_class()
    fake_commands = types.ModuleType(f"{fake_root}.commands")
    fake_cmd_params = types.ModuleType(f"{fake_root}.commands._params")
    fake_cmd_params.PARAMS = real_params.PARAMS
    fake_params = types.ModuleType(f"{fake_root}.param")
    fake_params.PARAMS = real_params.PARAMS
    fake_device = types.ModuleType(f"{fake_root}.device")
    fake_device.SUPPORTED_DEVICES = frozenset({"cpu", "cuda", "mps"})
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False),
        ),
    ))

    monkeypatch.setitem(sys.modules, fake_root, fake_pkg)
    monkeypatch.setitem(sys.modules, f"{fake_root}.providers", fake_providers)
    monkeypatch.setitem(sys.modules, f"{fake_root}.commands", fake_commands)
    monkeypatch.setitem(sys.modules, f"{fake_root}.commands._params", fake_cmd_params)
    monkeypatch.setitem(sys.modules, f"{fake_root}.param", fake_params)
    monkeypatch.setitem(sys.modules, f"{fake_root}.device", fake_device)
    monkeypatch.setenv("MODOFORGE_TTS_RUNTIME_PACKAGE", fake_root)
    monkeypatch.setenv("MODOFORGE_TTS_RUNTIME_NAME", runtime_dir)


def _reload_runtime_common():
    for mod in list(sys.modules):
        if mod.startswith((
            "modoforge_runtime_common",
            "modoforge_runtime_server_common",
        )):
            del sys.modules[mod]


@pytest.mark.parametrize("requested", ["cpu", "cuda:1", "mps"])
def test_runtime_device_resolver_preserves_explicit_device(
    runtime_common_path, monkeypatch, requested
):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True),
        ),
    ))
    _reload_runtime_common()
    from modoforge_runtime_common.device import resolve_device

    assert resolve_device(requested) == requested


def test_engine_session_uses_runtime_device_declaration(
    runtime_common_path, monkeypatch,
):
    _wire_runtime(monkeypatch, "tts-qwen", _QwenExtraInferenceProvider)
    sys.modules["fake_runtime_pkg.device"].SUPPORTED_DEVICES = frozenset({"cpu"})
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.service import EngineSession

    with pytest.raises(ValueError, match="unsupported device 'cuda'"):
        EngineSession(
            provider_name="qwen",
            model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            device="cuda",
            load_options={},
        )


def test_runtime_device_resolver_does_not_upgrade_explicit_cpu(
    runtime_common_path, monkeypatch,
):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True),
        ),
    ))
    _reload_runtime_common()
    from modoforge_runtime_common.device import resolve_device

    assert resolve_device("cpu") == "cpu"


def test_runtime_device_resolver_rejects_unavailable_explicit_cuda(
    runtime_common_path, monkeypatch,
):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True),
        ),
    ))
    _reload_runtime_common()
    from modoforge_runtime_common.device import resolve_device

    with pytest.raises(RuntimeError, match="not available"):
        resolve_device("cuda")


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_runtime_device_resolver_selects_best_available_device(
    runtime_common_path, monkeypatch, cuda_available, mps_available, expected
):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps_available)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    _reload_runtime_common()
    from modoforge_runtime_common.device import resolve_device

    assert resolve_device(None) == expected
    assert resolve_device("auto") == expected


def test_runtime_device_resolver_enforces_runtime_support(runtime_common_path):
    _reload_runtime_common()
    from modoforge_runtime_common.device import resolve_device

    with pytest.raises(ValueError, match="runtime supports: cuda"):
        resolve_device("cpu", {"cuda"})


def test_runtime_dtype_is_resolved_after_device(runtime_common_path):
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.device import resolve_dtype

    assert resolve_dtype(None, "cuda:1") == "bfloat16"
    assert resolve_dtype("auto", "cpu") == "float32"
    assert resolve_dtype("float16", "cpu") == "float16"


def test_runtime_server_state_reports_actual_resolved_device(
    runtime_common_path, tmp_path,
):
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.server import _state_store

    state_file = tmp_path / "state.json"
    session = types.SimpleNamespace(
        runtime_name="modoforge_tts_qwen_runtime",
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        requested_device=None,
        device="cuda:1",
    )

    _state_store(
        session,
        state_file=state_file,
        endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8123},
        parent_pid=123,
    ).write(status="ready")

    payload = json.loads(state_file.read_text(encoding="utf-8"))
    assert payload["device"] is None
    assert payload["resolved_device"] == "cuda:1"


class _NoopPreloadMixin:
    def preload(self, *, model, device, load_options):
        return None


class _F5FakeProvider(_NoopPreloadMixin):
    """Mirrors the real f5-tts provider signature."""
    name = "f5-tts"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        reference_audio=None,
        reference_text=None,
        sample_rate=None,
        speed=None,
        engine_options=None,
    ):
        type(self).last_call = dict(
            text=text, output=output,
            reference_audio=reference_audio, reference_text=reference_text,
            sample_rate=sample_rate, speed=speed,
            engine_options=engine_options,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _IndexTTSFakeProvider(_NoopPreloadMixin):
    """Mirrors the real indextts provider synthesize signature."""
    name = "indextts"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        reference_audio=None,
        emotion=None,
        engine_options=None,
    ):
        type(self).last_call = dict(
            text=text, output=output,
            reference_audio=reference_audio, emotion=emotion,
            engine_options=engine_options,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _QwenDefaultProvider(_NoopPreloadMixin):
    """Defaults here must remain provider-owned, not PARAMS-owned."""
    name = "qwen"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        voice="provider-default-voice",
        language="provider-default-language",
    ):
        type(self).last_call = dict(
            text=text, output=output, voice=voice, language=language,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _QwenExtraInferenceProvider(_NoopPreloadMixin):
    """Qwen exposes a passthrough ``extra_inference_args`` kwarg."""
    name = "qwen"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        extra_inference_args=None,
    ):
        type(self).last_call = dict(
            text=text, output=output,
            extra_inference_args=extra_inference_args,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _GptSovitsExtraInferenceProvider(_NoopPreloadMixin):
    """Mirrors providers with structured kwargs plus raw extra passthrough."""
    name = "gpt-sovits"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        speed=None,
        extra_inference_args=None,
    ):
        type(self).last_call = dict(
            text=text, output=output, speed=speed,
            extra_inference_args=extra_inference_args,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _CosyVoiceTopFieldsProvider(_NoopPreloadMixin):
    name = "cosyvoice"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        voice=None,
        mode=None,
        instructions=None,
        reference_audio=None,
        reference_text=None,
        sample_rate=None,
        stream=None,
        speed=None,
        text_frontend=None,
        extra_inference_args=None,
    ):
        type(self).last_call = dict(
            text=text, output=output,
            voice=voice, mode=mode, instructions=instructions,
            reference_audio=reference_audio, reference_text=reference_text,
            sample_rate=sample_rate, stream=stream,
            speed=speed, text_frontend=text_frontend,
            extra_inference_args=extra_inference_args,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _KokoroTopFieldsProvider(_NoopPreloadMixin):
    name = "kokoro"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        voice=None,
        language=None,
        sample_rate=None,
        speed=None,
        engine_options=None,
    ):
        type(self).last_call = dict(
            text=text, output=output, voice=voice, language=language,
            sample_rate=sample_rate, speed=speed,
            engine_options=engine_options,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _QwenTopFieldsProvider(_NoopPreloadMixin):
    name = "qwen"
    last_call = None

    def synthesize(
        self,
        *,
        text,
        output,
        voice=None,
        instructions=None,
        language=None,
        reference_audio=None,
        reference_text=None,
        voice_file=None,
        sample_rate=None,
        extra_inference_args=None,
    ):
        type(self).last_call = dict(
            text=text, output=output,
            voice=voice, instructions=instructions, language=language,
            reference_audio=reference_audio, reference_text=reference_text,
            voice_file=voice_file,
            sample_rate=sample_rate,
            extra_inference_args=extra_inference_args,
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _QwenBatchProvider(_NoopPreloadMixin):
    name = "qwen"
    batch_calls: list[list[str]] = []
    scalar_calls: list[str] = []

    def synthesize(
        self,
        *,
        text,
        output,
        voice=None,
        instructions=None,
        language=None,
        reference_audio=None,
        reference_text=None,
        voice_file=None,
        sample_rate=None,
        extra_inference_args=None,
    ):
        kwargs = {
            "text": text,
            "output": output,
            "voice": voice,
            "instructions": instructions,
            "language": language,
            "reference_audio": reference_audio,
            "reference_text": reference_text,
            "voice_file": voice_file,
            "sample_rate": sample_rate,
            "extra_inference_args": extra_inference_args,
        }
        type(self).scalar_calls.append(str(kwargs["text"]))
        Path(kwargs["output"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["output"]).write_bytes(b"fake-wav-bytes")

    def synthesize_batch(self, *, items):
        type(self).batch_calls.append([str(item["text"]) for item in items])
        for item in items:
            Path(item["output"]).parent.mkdir(parents=True, exist_ok=True)
            Path(item["output"]).write_bytes(b"fake-wav-bytes")


class _PreloadProvider:
    name = "qwen"
    preload_calls: list[dict] = []

    def preload(self, *, model, device, load_options):
        type(self).preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def synthesize(self, *, text, output):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake-wav-bytes")


class _FailAfterWriteProvider(_NoopPreloadMixin):
    name = "f5-tts"

    def synthesize(self, *, text, output, **_kwargs):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"partial")
        raise RuntimeError("provider failed after writing")


def test_synthesizer_payload_resolves_through_params_to_provider_kwargs(
    runtime_common_path, monkeypatch, tmp_path,
):
    """The exact wire payload produced by BaseHttpSynthesizer must
    populate the f5-tts provider with reference_audio/text/etc.
    """
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    out_path = str(tmp_path / "out.wav")
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")

    synth_envelope = dict(
        model="F5TTS_v1_Base",
        response_format="wav",
        voice="alice",
        speed=1.05,
        instructions="be cheerful",
        custom_id="0",
        input="hello world",
        extra_body={"modoforge": {
            "output": out_path,
            "reference_audio": str(ref_audio),
            "reference_text": "你好",
            "reference_language": "zh",
            "sample_rate": 24000,
        }},
    )
    req = SpeechRequest(**synth_envelope)

    session = EngineSession(
        provider_name="f5-tts",
        model="F5TTS_v1_Base",
        device="cpu",
        load_options={},
    )

    result = asyncio.run(session.synthesize_one(req))

    assert isinstance(result, dict)
    assert result["output"] == out_path
    assert result["voice"] == "alice"

    call = _F5FakeProvider.last_call
    assert call is not None
    assert call["text"] == "hello world"
    assert call["output"] == Path(out_path)
    assert call["reference_audio"] == ref_audio
    assert call["reference_text"] == "你好"
    assert call["sample_rate"] == 24000
    assert call["speed"] == 1.05


def test_synthesizer_batch_payload_resolves_through_params(
    runtime_common_path, monkeypatch, tmp_path,
):
    """Batch path: every item's flat ``extra_body.modoforge`` is resolved per-item."""
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechBatchRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    out0 = str(tmp_path / "0.wav")
    out1 = str(tmp_path / "1.wav")

    batch_payload = dict(
        model="F5TTS_v1_Base",
        response_format="wav",
        items=[
            dict(custom_id="0", input="hello",
                 extra_body={"modoforge": {
                     "output": out0, "reference_audio": str(ref_audio),
                     "reference_text": "你好",
                 }}),
            dict(custom_id="1", input="world",
                 extra_body={"modoforge": {
                     "output": out1, "reference_audio": str(ref_audio),
                     "reference_text": "你好",
                 }}),
        ],
    )
    req = SpeechBatchRequest(**batch_payload)

    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    result = asyncio.run(session.synthesize_batch(req))

    assert result["status"] == "completed"
    assert [it["status"] for it in result["items"]] == ["completed", "completed"]
    assert {it["output"] for it in result["items"]} == {out0, out1}
    assert _F5FakeProvider.last_call["reference_text"] == "你好"


def test_server_batch_uses_provider_synthesize_batch_in_micro_batches(
    runtime_common_path, monkeypatch, tmp_path,
):
    _QwenBatchProvider.batch_calls = []
    _QwenBatchProvider.scalar_calls = []
    _wire_runtime(monkeypatch, "tts-qwen", _QwenBatchProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechBatchRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    items = []
    for index in range(5):
        items.append(dict(
            custom_id=str(index),
            input=f"line-{index}",
            voice="Vivian",
            instructions="warm",
            extra_body={"modoforge": {
                "output": str(tmp_path / f"{index}.wav"),
                "language": "Chinese",
            }},
        ))
    req = SpeechBatchRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        items=items,
    )
    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={},
        batch_size=2,
    )

    result = asyncio.run(session.synthesize_batch(req))

    assert result["status"] == "completed"
    assert [item["status"] for item in result["items"]] == ["completed"] * 5
    assert _QwenBatchProvider.batch_calls == [
        ["line-0", "line-1"],
        ["line-2", "line-3"],
        ["line-4"],
    ]
    assert _QwenBatchProvider.scalar_calls == []
    assert session.model_info()["capabilities"]["batch_size"] == 2


def test_server_batch_size_one_uses_scalar_synthesis(
    runtime_common_path, monkeypatch, tmp_path,
):
    _QwenBatchProvider.batch_calls = []
    _QwenBatchProvider.scalar_calls = []
    _wire_runtime(monkeypatch, "tts-qwen", _QwenBatchProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechBatchRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    items = []
    for index in range(2):
        items.append(dict(
            custom_id=str(index),
            input=f"line-{index}",
            voice="Vivian",
            instructions="warm",
            extra_body={"modoforge": {
                "output": str(tmp_path / f"{index}.wav"),
                "language": "Chinese",
            }},
        ))
    req = SpeechBatchRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        items=items,
    )
    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={},
        batch_size=1,
    )

    result = asyncio.run(session.synthesize_batch(req))

    assert result["status"] == "completed"
    assert [item["status"] for item in result["items"]] == ["completed"] * 2
    assert _QwenBatchProvider.batch_calls == []
    assert _QwenBatchProvider.scalar_calls == ["line-0", "line-1"]
    assert session.model_info()["capabilities"]["batch_size"] == 1


def test_qwen_server_batch_writes_item_request_audit(
    runtime_common_path, monkeypatch, tmp_path,
):
    _QwenBatchProvider.batch_calls = []
    _QwenBatchProvider.scalar_calls = []
    _wire_runtime(monkeypatch, "tts-qwen", _QwenBatchProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechBatchRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    modoforge_home = Path(__import__("os").environ["MODOFORGE_HOME"])
    out0 = tmp_path / "0.wav"
    out1 = tmp_path / "1.wav"
    req = SpeechBatchRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        defaults={"extra_body": {"modoforge": {"language": "Chinese"}}},
        items=[
            dict(
                custom_id="a",
                input="第一句",
                voice="Vivian",
                instructions="warm",
                extra_body={"modoforge": {
                    "output": str(out0),
                    "extra_inference_args": {"temperature": 0.2, "seed": 7},
                }},
            ),
            dict(
                custom_id="b",
                input="第二句",
                voice="Vivian",
                instructions="calm",
                extra_body={"modoforge": {"output": str(out1)}},
            ),
        ],
    )
    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={"dtype": "bfloat16"},
        batch_size=2,
    )

    result = asyncio.run(session.synthesize_batch(req))

    assert result["status"] == "completed"
    audit_files = sorted((modoforge_home / "requests" / "tts-qwen").glob("*/*.json"))
    assert len(audit_files) == 1
    payload = json.loads(audit_files[0].read_text(encoding="utf-8"))
    assert payload["kind"] == "speech_batch"
    assert payload["runtime"] == "tts-qwen"
    assert payload["provider"] == "qwen"
    assert payload["load_options"] == {"dtype": "bfloat16"}
    assert [item["custom_id"] for item in payload["items"]] == ["a", "b"]
    first = payload["items"][0]
    assert first["raw_item"]["input"] == "第一句"
    assert first["top"]["instructions"] == "warm"
    assert first["bags"]["modoforge"]["language"] == "Chinese"
    assert first["bags"]["extra_inference_args"] == {"temperature": 0.2, "seed": 7}
    assert first["provider_kwargs"]["voice"] == "Vivian"
    assert first["provider_kwargs"]["instructions"] == "warm"
    assert first["provider_kwargs"]["extra_inference_args"] == {
        "temperature": 0.2,
        "seed": 7,
    }
    second = payload["items"][1]
    assert second["top"]["instructions"] == "calm"
    assert second["provider_kwargs"]["instructions"] == "calm"


def test_engine_session_preloads_provider_before_ready(
    runtime_common_path, monkeypatch,
):
    _PreloadProvider.preload_calls = []
    _wire_runtime(monkeypatch, "tts-qwen", _PreloadProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.service import EngineSession

    EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cuda:0",
        load_options={"dtype": "bfloat16"},
    )

    assert _PreloadProvider.preload_calls == [{
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "device": "cuda:0",
        "load_options": {"dtype": "bfloat16"},
    }]


def test_engine_session_resolves_dtype_after_device(
    runtime_common_path, monkeypatch,
):
    _PreloadProvider.preload_calls = []
    _wire_runtime(monkeypatch, "tts-qwen", _PreloadProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.service import EngineSession

    EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cpu",
        load_options={"dtype": "auto"},
    )

    assert _PreloadProvider.preload_calls[0]["device"] == "cpu"
    assert _PreloadProvider.preload_calls[0]["load_options"]["dtype"] == "float32"


def test_load_options_are_startup_only_not_provider_kwargs(
    runtime_common_path, monkeypatch, tmp_path,
):
    """``load_options`` initializes the provider but never reaches synthesize."""
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    out_path = str(tmp_path / "out.wav")

    req = SpeechRequest(
        model="F5TTS_v1_Base", input="hi", response_format="wav",
        extra_body={"modoforge": {
            "output": out_path, "reference_audio": str(ref_audio),
            "reference_text": "ni hao",
        }},
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu",
        # ``ode_method`` is an engine_options_key on tts-f5 with
        # ``load_options.ode_method`` in its request_sources. Verify the
        # resolver picks it up when the request omits the value.
        load_options={"ode_method": "midpoint"},
    )
    asyncio.run(session.synthesize_one(req))

    eo = _F5FakeProvider.last_call["engine_options"] or {}
    assert "ode_method" not in eo


def test_indextts_sampling_flags_resolve_to_engine_options(
    runtime_common_path, monkeypatch, tmp_path,
):
    _wire_runtime(monkeypatch, "tts-indextts", _IndexTTSFakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    req = SpeechRequest(
        model="IndexTeam/IndexTTS-2",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "do_sample": True,
            "no_do_sample": True,
        }},
    )
    session = EngineSession(
        provider_name="indextts",
        model="IndexTeam/IndexTTS-2",
        device="cpu",
        load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    assert _IndexTTSFakeProvider.last_call["engine_options"] == {
        "do_sample": True,
        "no_do_sample": True,
    }


def test_indextts_provider_translates_no_do_sample(
    monkeypatch, tmp_path,
):
    runtime_src = REPO_ROOT / "runtimes" / "tts-indextts" / "src"
    monkeypatch.syspath_prepend(str(runtime_src))
    from modoforge_tts_indextts_runtime.providers import engine as indextts_engine

    class FakeEngine:
        calls: list[dict] = []

        def infer(self, **kwargs):
            self.calls.append(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"fake-wav-bytes")

    fake_engine = FakeEngine()
    provider = indextts_engine.IndexTTSProvider()
    provider._engine = fake_engine
    provider._is_v2 = False
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")

    provider.synthesize(
        text="hi",
        output=tmp_path / "out.wav",
        reference_audio=ref_audio,
        emotion=None,
        engine_options={
            "do_sample": True,
            "no_do_sample": True,
            "temperature": 0.6,
        },
    )

    assert fake_engine.calls[0]["do_sample"] is False
    assert fake_engine.calls[0]["temperature"] == 0.6
    assert "no_do_sample" not in fake_engine.calls[0]


def test_param_defaults_do_not_override_provider_defaults(
    runtime_common_path, monkeypatch, tmp_path,
):
    _wire_runtime(monkeypatch, "tts-qwen", _QwenDefaultProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hi",
        extra_body={"modoforge": {"output": str(tmp_path / "out.wav")}},
    )
    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device="cpu",
        load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    call = _QwenDefaultProvider.last_call
    assert call["voice"] == "provider-default-voice"
    assert call["language"] == "provider-default-language"


def test_modoforge_engine_option_reaches_provider(
    runtime_common_path, monkeypatch, tmp_path,
):
    """A flat ``modoforge.<key>`` key for an engine_options_key spec
    lands in the provider's ``engine_options`` dict.
    """
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    req = SpeechRequest(
        model="F5TTS_v1_Base",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "reference_text": "ni hao",
            "ode_method": "midpoint",
        }},
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    assert _F5FakeProvider.last_call["engine_options"] == {"ode_method": "midpoint"}


def test_extra_inference_args_passthrough_to_provider(
    runtime_common_path, monkeypatch, tmp_path,
):
    _wire_runtime(monkeypatch, "tts-qwen", _QwenExtraInferenceProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "extra_inference_args": {
                "temperature": 0.8,
                "custom_flag": True,
            },
        }},
    )
    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device="cpu",
        load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    assert _QwenExtraInferenceProvider.last_call["extra_inference_args"] == {
        "temperature": 0.8,
        "custom_flag": True,
    }


def test_qwen_modoforge_generation_knobs_forward_to_extra_inference_args(
    runtime_common_path, monkeypatch, tmp_path,
):
    _wire_runtime(monkeypatch, "tts-qwen", _QwenExtraInferenceProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        input="hi",
        voice="Vivian",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "temperature": 0.6,
            "top_p": 0.8,
            "top_k": 40,
            "repetition_penalty": 1.1,
            "do_sample": True,
            "extra_inference_args": {
                "temperature": 0.9,
                "custom_flag": True,
            },
        }},
    )
    session = EngineSession(
        provider_name="qwen",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device="cpu",
        load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    assert _QwenExtraInferenceProvider.last_call["extra_inference_args"] == {
        "temperature": 0.6,
        "top_p": 0.8,
        "top_k": 40,
        "repetition_penalty": 1.1,
        "do_sample": True,
        "custom_flag": True,
    }


def test_gpt_sovits_speed_is_top_only(
    runtime_common_path, monkeypatch, tmp_path,
):
    """Structured ``speed`` comes only from top-level request data.

    A same-named ``modoforge`` value is ignored by the server conflict
    guard, and ``extra_inference_args.speed`` stays inside the explicit
    passthrough bag instead of becoming a structured kwarg.
    """
    _wire_runtime(monkeypatch, "tts-gpt-sovits", _GptSovitsExtraInferenceProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="gpt-sovits-v4",
        input="hi",
        speed=1.25,
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "speed": 0.8,
            "extra_inference_args": {"speed": 0.5, "streaming_mode": False},
        }},
    )
    session = EngineSession(
        provider_name="gpt-sovits",
        model="gpt-sovits-v4",
        device="cpu",
        load_options={},
    )
    asyncio.run(session.synthesize_one(req))

    assert _GptSovitsExtraInferenceProvider.last_call["speed"] == 1.25
    assert _GptSovitsExtraInferenceProvider.last_call["extra_inference_args"] == {
        "speed": 0.5,
        "streaming_mode": False,
    }


def test_cosyvoice_top_level_fields_are_single_source(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-cosyvoice", _CosyVoiceTopFieldsProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="iic/CosyVoice2-0.5B",
        input="hi",
        voice="top-voice",
        speed=1.4,
        instructions="top instructions",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "mode": "instruct",
            "voice": "nested-voice",
            "speed": 0.5,
            "instructions": "nested instructions",
            "extra_inference_args": {"speed": 0.2},
        }},
    )
    session = EngineSession(
        provider_name="cosyvoice", model="iic/CosyVoice2-0.5B",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(req))

    call = _CosyVoiceTopFieldsProvider.last_call
    assert call["voice"] == "top-voice"
    assert call["speed"] == 1.4
    assert call["instructions"] == "top instructions"
    assert call["extra_inference_args"] == {"speed": 0.2}
    assert "modoforge.voice" in caplog.text
    assert "modoforge.speed" in caplog.text
    assert "modoforge.instructions" in caplog.text


def test_kokoro_top_level_fields_are_single_source(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-kokoro", _KokoroTopFieldsProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="hexgrad/Kokoro-82M",
        input="hi",
        voice="af_bella",
        speed=1.2,
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "voice": "am_michael",
            "speed": 0.5,
            "extra_inference_args": {"speed": 0.2},
        }},
    )
    session = EngineSession(
        provider_name="kokoro", model="hexgrad/Kokoro-82M",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(req))

    call = _KokoroTopFieldsProvider.last_call
    assert call["voice"] == "af_bella"
    assert call["speed"] == 1.2
    assert "extra_inference_args" not in call
    assert "modoforge.voice" in caplog.text
    assert "modoforge.speed" in caplog.text


def test_kokoro_optional_args_may_be_omitted(
    runtime_common_path, monkeypatch, tmp_path,
):
    _wire_runtime(monkeypatch, "tts-kokoro", _KokoroTopFieldsProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    out_path = tmp_path / "out.wav"
    req = SpeechRequest(
        model="hexgrad/Kokoro-82M",
        input="hi",
        voice="af_bella",
        extra_body={"modoforge": {"output": str(out_path)}},
    )
    session = EngineSession(
        provider_name="kokoro",
        model="hexgrad/Kokoro-82M",
        device="cpu",
        load_options={},
    )

    result = asyncio.run(session.synthesize_one(req))

    assert result["output"] == str(out_path)
    call = _KokoroTopFieldsProvider.last_call
    assert call["voice"] == "af_bella"
    assert call["sample_rate"] is None


def test_qwen_top_level_fields_are_single_source(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-qwen", _QwenTopFieldsProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    req = SpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hi",
        voice="top-voice",
        instructions="top instructions",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "voice": "nested-voice",
            "instructions": "nested instructions",
        }},
    )
    session = EngineSession(
        provider_name="qwen", model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(req))

    call = _QwenTopFieldsProvider.last_call
    assert call["voice"] == "top-voice"
    assert call["instructions"] == "top instructions"
    assert "modoforge.voice" in caplog.text
    assert "modoforge.instructions" in caplog.text


def test_unknown_modoforge_key_is_warned_and_dropped(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    req = SpeechRequest(
        model="F5TTS_v1_Base",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "reference_text": "ni hao",
            "totally_made_up_key": 42,
        }},
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_common.request"):
        asyncio.run(session.synthesize_one(req))

    assert "totally_made_up_key" in caplog.text
    # Unknown key never reached the provider.
    eo = _F5FakeProvider.last_call["engine_options"] or {}
    assert "totally_made_up_key" not in eo


def test_non_modoforge_extra_body_subkey_is_warned_and_ignored(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    req = SpeechRequest(
        model="F5TTS_v1_Base",
        input="hi",
        extra_body={
            "modoforge": {
                "output": str(tmp_path / "out.wav"),
                "reference_audio": str(ref_audio),
                "reference_text": "ni hao",
            },
            "runtime_options": {"ode_method": "midpoint"},
        },
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_common.request"):
        asyncio.run(session.synthesize_one(req))

    assert "runtime_options" in caplog.text
    eo = _F5FakeProvider.last_call["engine_options"] or {}
    # The legacy nested scope was NOT consumed.
    assert "ode_method" not in eo


def test_top_level_field_wins_over_modoforge_duplicate(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    req = SpeechRequest(
        model="F5TTS_v1_Base",
        input="hi",
        speed=1.5,
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "reference_text": "ni hao",
            "speed": 9.9,
        }},
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_server_common.tts.service"):
        asyncio.run(session.synthesize_one(req))

    assert _F5FakeProvider.last_call["speed"] == 1.5
    assert "modoforge.speed" in caplog.text


def test_extra_inference_args_dropped_when_provider_lacks_kwarg(
    runtime_common_path, monkeypatch, tmp_path, caplog,
):
    _wire_runtime(monkeypatch, "tts-f5", _F5FakeProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"x")
    req = SpeechRequest(
        model="F5TTS_v1_Base",
        input="hi",
        extra_body={"modoforge": {
            "output": str(tmp_path / "out.wav"),
            "reference_audio": str(ref_audio),
            "reference_text": "ni hao",
            "extra_inference_args": {"vendor_knob": 1},
        }},
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    with caplog.at_level(logging.WARNING, logger="modoforge_runtime_common.request"):
        asyncio.run(session.synthesize_one(req))

    assert "extra_inference_args" in caplog.text
    assert "vendor_knob" in caplog.text


def test_unknown_payload_fields_are_rejected(runtime_common_path):
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest

    with pytest.raises(ValidationError):
        SpeechRequest(model="m", input="hi", extar={"output": "/abs/out.wav"})


def test_top_level_extra_field_is_rejected(runtime_common_path):
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest

    with pytest.raises(ValidationError):
        SpeechRequest(model="m", input="hi", extra={"foo": 1})


def test_top_level_extra_inference_args_is_rejected(runtime_common_path):
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechRequest

    with pytest.raises(ValidationError):
        SpeechRequest(model="m", input="hi", extra_inference_args={"foo": 1})


def test_batch_failure_removes_partial_output(runtime_common_path, monkeypatch, tmp_path):
    _wire_runtime(monkeypatch, "tts-f5", _FailAfterWriteProvider)
    _reload_runtime_common()
    from modoforge_runtime_server_common.tts.schema import SpeechBatchRequest
    from modoforge_runtime_server_common.tts.service import EngineSession

    out_path = tmp_path / "partial.wav"
    req = SpeechBatchRequest(
        model="F5TTS_v1_Base",
        items=[dict(custom_id="0", input="hi",
                    extra_body={"modoforge": {"output": str(out_path)}})],
    )
    session = EngineSession(
        provider_name="f5-tts", model="F5TTS_v1_Base",
        device="cpu", load_options={},
    )
    result = asyncio.run(session.synthesize_batch(req))

    assert result["status"] == "completed_with_errors"
    assert not out_path.exists()
