"""CLI surface tests for modoforge-tts-cosyvoice-runtime."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modoforge_tts_cosyvoice_runtime import cli, providers
from modoforge_tts_cosyvoice_runtime.providers.base import TTSRuntimeProvider


class StubCosyVoiceProvider(TTSRuntimeProvider):
    name = "cosyvoice"
    last_call: dict | None = None
    preload_calls: list[dict] = []
    synthesize_calls: list[dict] = []
    download_calls: list[dict] = []
    last_voice_convert: dict | None = None

    def synthesize(
        self, *, text, output, voice, mode, instructions,
        reference_audio, reference_text, sample_rate, stream, speed,
        text_frontend,
        extra_inference_args=None,
    ):
        call = {
            "text": text,
            "output": str(output),
            "voice": voice,
            "mode": mode,
            "instructions": instructions,
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "sample_rate": sample_rate,
            "stream": stream,
            "speed": speed,
            "text_frontend": text_frontend,
            "extra_inference_args": dict(extra_inference_args or {}),
        }
        StubCosyVoiceProvider.last_call = call
        StubCosyVoiceProvider.synthesize_calls.append(call)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav-data")

    def health_check(self):
        return True, "stub ready"

    def preload(self, *, model, device, load_options):
        StubCosyVoiceProvider.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def download_model(self, *, model, device):
        StubCosyVoiceProvider.download_calls.append(
            {"model": model, "device": device}
        )

    def voice_convert(
        self, *, source_audio, reference_audio, output,
        sample_rate, stream, speed, extra_inference_args=None,
    ):
        StubCosyVoiceProvider.last_voice_convert = {
            "source_audio": str(source_audio),
            "reference_audio": str(reference_audio),
            "output": str(output),
            "sample_rate": sample_rate,
            "stream": stream,
            "speed": speed,
            "extra_inference_args": dict(extra_inference_args or {}),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav-data")


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(
        providers._TTS_PROVIDERS, "cosyvoice", StubCosyVoiceProvider,
    )
    StubCosyVoiceProvider.last_call = None
    StubCosyVoiceProvider.preload_calls = []
    StubCosyVoiceProvider.synthesize_calls = []
    StubCosyVoiceProvider.download_calls = []
    StubCosyVoiceProvider.last_voice_convert = None
    return StubCosyVoiceProvider


def _write(path: Path, content: str = "hello") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestSynthesizeRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--input", "--output"],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
        argv = [
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "hello",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "default",
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit):
            cli.main(argv)


class TestSynthesizeCommand:
    def test_with_voice(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "hello world",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "Cherry",
        ])
        assert rc == 0
        assert (tmp_path / "out.wav").is_file()
        assert stub_provider.last_call["text"] == "hello world"
        assert stub_provider.last_call["voice"] == "Cherry"

    def test_with_zero_shot(self, stub_provider, tmp_path):
        ref_audio = tmp_path / "ref.wav"
        ref_audio.write_bytes(b"wav")
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "hello",
            "--reference-audio", str(ref_audio),
            "--reference-text", "reference transcript",
            "--output", str(tmp_path / "out.wav"),
        ])
        assert rc == 0
        assert stub_provider.last_call["reference_audio"] == str(ref_audio)
        assert stub_provider.last_call["reference_text"] == "reference transcript"

    def test_segments_manifest_uses_native_speakers(self, stub_provider, tmp_path):
        manifest = tmp_path / "segments.json"
        manifest.write_text(json.dumps({
            "defaults": {"mode": "sft", "sample_rate": 24000},
            "segments": [
                {"id": "alice-1", "text": "你好", "voice": "中文女"},
                {"id": "bob-1", "text": "hello", "mode": "zero-shot"},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        out_dir = tmp_path / "wavs"
        result = tmp_path / "result.json"
        rc = cli.main([
            "synthesize-segments",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice-300M-SFT",
            "--device", "cpu",
            "--input-json", str(manifest),
            "--output-dir", str(out_dir),
            "--output-json", str(result),
        ])
        assert rc == 0
        assert result.is_file()
        assert [c["voice"] for c in stub_provider.synthesize_calls] == ["中文女", None]
        assert stub_provider.synthesize_calls[1]["mode"] == "zero-shot"

    def test_with_cosyvoice_specific_options(self, stub_provider, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "modoforge_tts_cosyvoice_runtime.device.resolve_runtime_device",
            lambda requested, _supported: requested,
        )
        ref_audio = tmp_path / "ref.wav"
        ref_audio.write_bytes(b"wav")
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cuda:0",
            "--input", "hello",
            "--reference-audio", str(ref_audio),
            "--instructions", "calm",
            "--output", str(tmp_path / "out.wav"),
            "--mode", "instruct2",
            "--stream",
            "--speed", "1.2",
            "--no-text-frontend",
            "--load-jit",
            "--load-trt",
            "--load-vllm",
            "--fp16",
            "--trt-concurrent", "2",
        ])
        assert rc == 0
        assert stub_provider.last_call["mode"] == "instruct2"
        assert stub_provider.last_call["instructions"] == "calm"
        assert stub_provider.last_call["stream"] is True
        assert stub_provider.last_call["speed"] == 1.2
        assert stub_provider.last_call["text_frontend"] is False
        assert stub_provider.preload_calls[0] == {
            "model": "iic/CosyVoice2-0.5B",
            "device": "cuda:0",
            "load_options": {
                "load_jit": True,
                "load_trt": True,
                "load_vllm": True,
                "fp16": True,
                "trt_concurrent": 2,
            },
        }

    def test_relative_text_file_rejected(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "hello",
            "--output", "relative_out.wav",
            "--voice", "Cherry",
        ])
        assert rc == 20

    def test_empty_input_rejected(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "   ",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "Cherry",
        ])
        assert rc == 20

    def test_unknown_provider(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "nope",
            "--model", "x",
            "--device", "cpu",
            "--input", "hello",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "Cherry",
        ])
        assert rc == 20


class TestCloneCommand:
    def test_writes_artifacts_and_emits_stdout_json(self, stub_provider, tmp_path, capsys):
        ref_audio = tmp_path / "ref.wav"
        ref_audio.write_bytes(b"wav")
        ref_text = _write(tmp_path / "ref.txt", "transcript")
        artifact_dir = tmp_path / "artifacts"
        rc = cli.main([
            "clone",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--reference-audio", str(ref_audio),
            "--reference-text", ref_text.read_text(encoding="utf-8"),
            "--artifact-dir", str(artifact_dir),
        ])
        assert rc == 0
        assert (artifact_dir / "reference.wav").is_file()
        payload = json.loads(capsys.readouterr().out)
        assert payload["mode"] == "reference-zero-shot"
        assert payload["model"] == "iic/CosyVoice2-0.5B"
        args = payload["args"]
        assert args["reference-audio"] == "reference.wav"
        assert args["reference-text"] == "transcript"


class TestModelsPull:
    @pytest.mark.parametrize("identity_args", ((), ("--kind", "tts")))
    def test_calls_provider_download(self, stub_provider, identity_args):
        rc = cli.main([
            "models", "pull",
            *identity_args,
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
        ])
        assert rc == 0
        assert stub_provider.download_calls == [
            {"model": "iic/CosyVoice2-0.5B", "device": "cpu"}
        ]

    def test_unknown_model(self, stub_provider):
        rc = cli.main([
            "models", "pull",
            "--provider", "cosyvoice",
            "--model", "nope",
            "--device", "cpu",
        ])
        assert rc == 20


class TestProvidersList:
    def test_outputs_registered_providers(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "cosyvoice" in out
        assert "iic/CosyVoice2-0.5B" in out


class TestDoctor:
    def test_runs(self, stub_provider, capsys):
        rc = cli.main(["doctor"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "modoforge-tts-cosyvoice-runtime" in out


class TestInferenceArgPassThrough:
    def test_inference_args_parsed_as_json(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "hi",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "Cherry",
            "--extra-inference-args", "min_token_count=8",
            "--extra-inference-args", "use_kv_cache=true",
        ])
        assert rc == 0
        assert stub_provider.last_call["extra_inference_args"] == {
            "min_token_count": 8,
            "use_kv_cache": True,
        }

    def test_invalid_kv_pair_rejected(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice2-0.5B",
            "--device", "cpu",
            "--input", "hi",
            "--output", str(tmp_path / "out.wav"),
            "--voice", "Cherry",
            "--extra-inference-args", "no_equals",
        ])
        assert rc == 20


class TestInstructMode:
    def test_v1_instruct_mode_with_inline_instructions(self, stub_provider, tmp_path):
        rc = cli.main([
            "synthesize",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice-300M-Instruct",
            "--device", "cpu",
            "--input", "hi",
            "--output", str(tmp_path / "out.wav"),
            "--mode", "instruct",
            "--voice", "Cherry",
            "--instructions", "calm",
        ])
        assert rc == 0
        assert stub_provider.last_call["mode"] == "instruct"
        assert stub_provider.last_call["instructions"] == "calm"


class TestDesignCommand:
    def test_design_subcommand_is_removed(self):
        with pytest.raises(SystemExit):
            cli.main(["design"])


class TestVoiceConvertCommand:
    def test_writes_output(self, stub_provider, tmp_path):
        src = tmp_path / "src.wav"
        src.write_bytes(b"src")
        ref = tmp_path / "ref.wav"
        ref.write_bytes(b"ref")
        out = tmp_path / "vc.wav"
        rc = cli.main([
            "voice-convert",
            "--provider", "cosyvoice",
            "--model", "iic/CosyVoice-300M",
            "--device", "cpu",
            "--source-audio", str(src),
            "--reference-audio", str(ref),
            "--output", str(out),
            "--extra-inference-args", "speed=1.1",
        ])
        assert rc == 0
        assert out.is_file()
        assert stub_provider.last_voice_convert["source_audio"] == str(src)
        assert stub_provider.last_voice_convert["reference_audio"] == str(ref)
        assert stub_provider.last_voice_convert["extra_inference_args"] == {"speed": 1.1}
