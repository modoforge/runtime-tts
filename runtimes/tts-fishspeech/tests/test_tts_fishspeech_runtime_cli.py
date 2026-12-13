"""CLI, manifest, and image contracts for modoforge-tts-fishspeech-runtime."""

from __future__ import annotations

import inspect
import json
import os
import tomllib
from pathlib import Path

import pytest
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL
from modoforge_runtime_protocol.tts import CLONE

from modoforge_tts_fishspeech_runtime import cli, device, param, providers, runtime

RUNTIME_DIR = Path(__file__).resolve().parents[1]

_FORBIDDEN_PROVIDER_KEYS = frozenset({
    "default_language",
    "language_aliases",
    "language_modes",
    "language_support_notes",
    "preset_voices",
    "preset_voice_details",
    "supported_chinese_dialects",
    "supported_languages",
})


class StubFishSpeechProvider:
    name = "fishspeech"

    def __init__(self) -> None:
        self.preload_calls: list[dict] = []
        self.synthesize_calls: list[dict] = []
        self.download_calls: list[str] = []
        self.download_error: Exception | None = None

    def preload(self, *, model, device, load_options):
        self.preload_calls.append({
            "model": model,
            "device": device,
            "load_options": dict(load_options),
        })

    def synthesize(
        self,
        *,
        text,
        output,
        reference_audio,
        reference_text,
        engine_options=None,
    ):
        self.synthesize_calls.append({
            "text": text,
            "output": str(output),
            "reference_audio": str(reference_audio) if reference_audio else None,
            "reference_text": reference_text,
            "engine_options": dict(engine_options or {}),
        })
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"wav")

    def download_model(self, *, model):
        self.download_calls.append(model)
        if self.download_error is not None:
            raise self.download_error


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> StubFishSpeechProvider:
    stub = StubFishSpeechProvider()
    monkeypatch.setitem(providers._TTS_PROVIDERS, "fishspeech", lambda: stub)
    return stub


def test_synthesize_exposes_memory_cache_and_v3_knobs_but_not_hosted_latency(
    tmp_path: Path,
) -> None:
    parser = cli.build_cli().parser
    out = str(tmp_path / "out.wav")
    args = parser.parse_args([
        "synthesize",
        "--provider", "fishspeech",
        "--model", "fishaudio/drama-3",
        "--device", "cuda",
        "--input", "hello",
        "--output", out,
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
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args([
            "synthesize",
            "--provider", "fishspeech",
            "--model", "fishaudio/s2-pro",
            "--device", "cpu",
            "--input", "hello",
            "--output", out,
            "--latency", "balanced",
        ])
    assert exit_info.value.code == 2


def test_synthesize_routes_reference_sampling_to_load_options(
    stub_provider: StubFishSpeechProvider, tmp_path: Path,
) -> None:
    out = tmp_path / "out.wav"
    assert cli.main([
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
    ]) == 0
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


def test_synthesize_segments_use_reference_ids(
    stub_provider: StubFishSpeechProvider, tmp_path: Path,
) -> None:
    manifest = tmp_path / "segments.json"
    manifest.write_text(json.dumps({
        "segments": [
            {"id": "a", "text": "hello", "reference_id": "alice"},
            {"id": "b", "text": "hi", "reference_id": "bob"},
        ]
    }), encoding="utf-8")

    assert cli.main([
        "synthesize-segments",
        "--provider", "fishspeech",
        "--model", "fishaudio/s2-pro",
        "--device", "cpu",
        "--input-json", str(manifest),
        "--output-dir", str(tmp_path / "wavs"),
        "--output-json", str(tmp_path / "result.json"),
    ]) == 0
    assert [
        c["engine_options"]["reference_id"] for c in stub_provider.synthesize_calls
    ] == ["alice", "bob"]


def test_image_dependencies_and_profiles() -> None:
    config = tomllib.loads(
        (RUNTIME_DIR / "pyproject.toml").read_text(encoding="utf-8")
    )["tool"]["modoforge"]["runtime"]
    assert "libportaudio2" in config["apt"]["runtime"]
    assert {"build-essential", "portaudio19-dev"} <= set(config["apt"]["build"])
    assert {image["profile"] for image in config["images"]} == {"cpu", "cuda"}
    assert all("-ffmpeg" in image["base"] for image in config["images"])


def test_protocol_manifest_and_real_provider_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for provider_cls in providers._TTS_PROVIDERS.values():
        assert tuple(inspect.signature(provider_cls.download_model).parameters)[1:] == ("model",)
        real_params = inspect.signature(provider_cls.synthesize).parameters
        stub_params = inspect.signature(StubFishSpeechProvider.synthesize).parameters
        assert [
            (name, p.default is inspect.Signature.empty) for name, p in real_params.items()
        ] == [
            (name, p.default is inspect.Signature.empty) for name, p in stub_params.items()
        ]

    modoforge_sources = {
        token.partition(".")[2]
        for spec in param.PARAMS.values()
        for token in spec.request_sources
        if token.startswith("modoforge.")
    }
    assert "output" in modoforge_sources
    clone_required = {
        parameter.key for parameter in param.COMMANDS["clone"].parameters if parameter.required
    }
    assert {flag.name[2:] for flag in CLONE.flags if flag.required} <= clone_required

    assert cli.main(["manifest", "provider"]) == 0
    provider_payload = json.loads(capsys.readouterr().out)
    assert provider_payload["runtime"] == "tts-fishspeech"
    assert provider_payload["provider"] == "fishspeech"
    assert "supported_models" not in provider_payload
    assert "parameters" not in provider_payload
    assert "parameter_specs" not in provider_payload
    assert _FORBIDDEN_PROVIDER_KEYS.isdisjoint(provider_payload)
    assert "provider_other" not in provider_payload["tts_capabilities"]

    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    assert json.loads(capsys.readouterr().out)["supported_models"]

    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    input_path.write_text('{"profile": "test"}\n', encoding="utf-8")
    assert cli.main([
        "manifest", "install", "--input", str(input_path), "--output", str(output_path),
    ]) == 0
    assert {"parameters", "parameter_specs", "providers"}.isdisjoint(
        json.loads(output_path.read_text(encoding="utf-8"))
    )

    assert cli.main(["models", "list", "--validated"]) == 0
    models_payload = json.loads(capsys.readouterr().out)
    assert models_payload["provider"] == "fishspeech"
    families = {entry["id"]: entry["model_family"] for entry in models_payload["models"]}
    assert all(families.values())
    assert families["fishaudio/s2-pro"] == "fishspeech.s2"
    assert families["fishaudio/drama-3"] == "fishspeech.drama3"
    declared_families = provider_payload["model_families"]
    assert set(declared_families) == set(families.values())
    assert len(declared_families) == len(set(families.values()))
    for entry in models_payload["models"]:
        assert entry["status"] == "validated"
        assert entry["downloaded"] is False
        assert "path" not in entry
        assert "provider_other" not in entry["tts_capabilities"]


def test_models_download_commands(
    stub_provider: StubFishSpeechProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_device(_requested):
        raise AssertionError("model download must not resolve a device")

    monkeypatch.setattr(device, "resolve_device", fail_device)
    default = runtime.RUNTIME.provider_metadata("tts", "fishspeech")["default_model"]
    pull = MODELS_PULL.argv(kind="tts", provider="fishspeech", model=default)

    assert cli.main(pull) == 0
    pull_lines = capsys.readouterr().out.splitlines()
    assert "  providers tts:fishspeech" in pull_lines and "[1/1] fishspeech" in pull_lines

    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert stub_provider.download_calls == [default, default]
    capsys.readouterr()

    assert cli.main(MODELS_PREFETCH.argv(kind="tts", provider="fishspeech", all=True)) == 0
    assert stub_provider.download_calls[2:] == list(runtime.RUNTIME.model_ids("tts", "fishspeech"))
    capsys.readouterr()

    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for rejected in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", "fishspeech"],
        [*MODELS_PREFETCH.argv(), "--model", default],
    ):
        with pytest.raises(SystemExit) as exit_info:
            parser.parse_args(rejected)
        assert exit_info.value.code == 2

    count_before = len(stub_provider.download_calls)
    stub_provider.download_error = MissingDependencyError("extra absent")
    assert cli.main(MODELS_PREFETCH.argv()) == 10
    assert len(stub_provider.download_calls) == count_before + 1


def test_configure_runtime_environment_sets_domain_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path / "models"))

    runtime.configure_runtime_environment()

    cache = tmp_path / "models" / "tts_fishspeech" / "_cache"
    assert os.environ["XDG_CACHE_HOME"] == str(cache)
    assert os.environ["HF_HOME"] == str(cache / "huggingface")
    assert os.environ["HF_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache / "huggingface" / "hub")
    assert os.environ["TORCH_HOME"] == str(cache / "torch")
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
