"""CLI surface tests for modoforge-tts-gpt-sovits-runtime."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modoforge_tts_gpt_sovits_runtime import cli, providers


class StubGPTSoVITSProvider:
    name = "gpt-sovits"
    last_call: dict | None = None
    preload_calls: list[dict] = []

    def synthesize(
        self, *, text, target_language, output,
        reference_audio, reference_text,
        reference_language, sample_rate,
        text_split_method="cut0", top_k=15, top_p=1.0, temperature=1.0,
        repetition_penalty=1.35, batch_size=1, batch_threshold=0.75,
        split_bucket=True, speed=1.0, fragment_interval=0.3,
        seed=-1, parallel_infer=True, sample_steps=None,
        extra_inference_args=None,
    ):
        StubGPTSoVITSProvider.last_call = {
            "text": text,
            "target_language": target_language,
            "output": str(output),
            "reference_audio": str(reference_audio),
            "reference_text": reference_text,
            "reference_language": reference_language,
            "sample_rate": sample_rate,
            "text_split_method": text_split_method,
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
            "batch_size": batch_size,
            "batch_threshold": batch_threshold,
            "split_bucket": split_bucket,
            "speed": speed,
            "fragment_interval": fragment_interval,
            "seed": seed,
            "parallel_infer": parallel_infer,
            "sample_steps": sample_steps,
            "extra_inference_args": dict(extra_inference_args or {}),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"wav")

    def preload(self, *, model, device, load_options):
        StubGPTSoVITSProvider.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model):
        return None


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(
        providers._TTS_PROVIDERS, "gpt-sovits", StubGPTSoVITSProvider,
    )
    StubGPTSoVITSProvider.last_call = None
    StubGPTSoVITSProvider.preload_calls = []
    return StubGPTSoVITSProvider


def _write(path: Path, content: str = "hello") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _common_synth_args(tmp_path: Path) -> list[str]:
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"wav")
    gpt_model = tmp_path / "s1.ckpt"
    gpt_model.write_bytes(b"x")
    sovits_model = tmp_path / "s2G.pth"
    sovits_model.write_bytes(b"x")
    return [
        "synthesize",
        "--provider", "gpt-sovits",
        "--device", "cpu",
        "--gpt-model", str(gpt_model),
        "--sovits-model", str(sovits_model),
        "--reference-audio", str(ref_audio),
        "--reference-text", "参考",
        "--reference-language", "zh",
        "--input", "你好",
        "--target-language", "zh",
        "--output", str(tmp_path / "out.wav"),
    ]


class TestSynthesizeRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        [
            "--provider", "--gpt-model", "--sovits-model",
            "--reference-audio", "--reference-text", "--reference-language",
            "--input", "--target-language", "--output",
        ],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
        argv = _common_synth_args(tmp_path)
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit):
            cli.main(argv)


class TestSynthesizeCommand:
    def test_writes_output(self, stub_provider, tmp_path):
        argv = _common_synth_args(tmp_path)
        rc = cli.main(argv)
        assert rc == 0
        assert (tmp_path / "out.wav").is_file()
        call = stub_provider.last_call
        assert call["text"] == "你好"
        assert call["reference_text"] == "参考"
        assert call["target_language"] == "zh"
        assert call["top_k"] == 15
        assert call["top_p"] == 1.0
        assert call["temperature"] == 1.0
        assert call["repetition_penalty"] == 1.35
        assert call["batch_size"] == 1
        assert call["split_bucket"] is True
        assert call["parallel_infer"] is True
        assert call["text_split_method"] == "cut0"
        assert call["extra_inference_args"] == {}
        assert call["speed"] == 1.0

    def test_relative_path_rejected(self, stub_provider, tmp_path):
        argv = _common_synth_args(tmp_path)
        idx = argv.index("--gpt-model")
        argv[idx + 1] = "relative.ckpt"
        rc = cli.main(argv)
        assert rc == 20

    def test_engine_flags_propagate(self, stub_provider, tmp_path):
        argv = _common_synth_args(tmp_path) + [
            "--top-k", "20",
            "--top-p", "0.7",
            "--temperature", "0.6",
            "--repetition-penalty", "1.2",
            "--batch-size", "4",
            "--batch-threshold", "0.5",
            "--no-split-bucket",
            "--speed", "1.1",
            "--fragment-interval", "0.5",
            "--seed", "42",
            "--no-parallel-infer",
            "--sample-steps", "32",
            "--fp16",
            "--text-split-method", "cut5",
            "--extra-inference-args", "streaming_mode=false",
            "--extra-inference-args", "min_chunk_length=16",
        ]
        rc = cli.main(argv)
        assert rc == 0
        call = stub_provider.last_call
        assert call["top_k"] == 20
        assert call["top_p"] == 0.7
        assert call["temperature"] == 0.6
        assert call["repetition_penalty"] == 1.2
        assert call["batch_size"] == 4
        assert call["batch_threshold"] == 0.5
        assert call["split_bucket"] is False
        assert call["speed"] == 1.1
        assert call["fragment_interval"] == 0.5
        assert call["seed"] == 42
        assert call["parallel_infer"] is False
        assert call["sample_steps"] == 32
        assert stub_provider.preload_calls[0]["load_options"]["fp16"] is True
        assert call["text_split_method"] == "cut5"
        assert call["extra_inference_args"] == {
            "streaming_mode": False,
            "min_chunk_length": 16,
        }


class TestCloneCommand:
    def test_writes_artifacts_and_emits_stdout_json(self, stub_provider, tmp_path, capsys):
        ref_audio = tmp_path / "ref.wav"
        ref_audio.write_bytes(b"wav")
        ref_text = _write(tmp_path / "ref.txt", "参考")
        gpt_model = tmp_path / "s1.ckpt"
        gpt_model.write_bytes(b"x")
        sovits_model = tmp_path / "s2G.pth"
        sovits_model.write_bytes(b"x")
        artifact_dir = tmp_path / "artifacts"
        rc = cli.main([
            "clone",
            "--provider", "gpt-sovits",
            "--device", "cpu",
            "--gpt-model", str(gpt_model),
            "--sovits-model", str(sovits_model),
            "--reference-audio", str(ref_audio),
            "--reference-text", ref_text.read_text(encoding="utf-8"),
            "--reference-language", "zh",
            "--artifact-dir", str(artifact_dir),
        ])
        assert rc == 0
        assert (artifact_dir / "reference.wav").is_file()
        payload = json.loads(capsys.readouterr().out)
        assert payload["mode"] == "freeze-file"
        assert payload["gpt-model"] == str(gpt_model.resolve())
        assert payload["sovits-model"] == str(sovits_model.resolve())
        args = payload["args"]
        assert args["reference-audio"] == "reference.wav"
        assert args["reference-text"] == "参考"
        assert args["reference-language"] == "zh"


class TestModelsPull:
    def test_pull_downloads_validated_bundle(self, stub_provider):
        rc = cli.main([
            "models", "pull",
            "--provider", "gpt-sovits",
            "--model", "gpt-sovits-v4",
        ])
        assert rc == 0


class TestProvidersList:
    def test_outputs_registered_providers(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "gpt-sovits" in out
        assert "gpt-sovits-v4" in out


class TestDoctor:
    def test_runs(self, stub_provider, capsys):
        rc = cli.main(["doctor"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "modoforge-tts-gpt-sovits-runtime" in out

    def test_environment_only_skips_pretrained_weights(self, stub_provider, capsys):
        assert cli.main(["doctor", "--environment-only"]) == 0
        out = capsys.readouterr().out
        assert "models/tts_gpt_sovits/pretrained:" not in out
        assert "third_party/GPT-SoVITS:" in out
        assert "tts providers:" in out
