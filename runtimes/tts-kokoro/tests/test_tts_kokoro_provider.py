"""Provider asset, pipeline, and download tests for modoforge-tts-kokoro-runtime."""

from __future__ import annotations

import io
import shlex
import ssl
import sys
import types
import warnings
from pathlib import Path
from types import ModuleType

import pytest
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_protocol.commands import ENVELOPE_ERROR_FLAG, MODELS_PULL

from modoforge_tts_kokoro_runtime import cli, runtime
from modoforge_tts_kokoro_runtime import manifest as kokoro_manifest
from modoforge_tts_kokoro_runtime.providers import kokoro as kokoro_provider
from modoforge_tts_kokoro_runtime.providers.kokoro import (
    KokoroProvider,
    _NativeKokoroEngine,
)


def test_health_check_accepts_bundled_espeak_without_system_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = tmp_path / "libespeak-ng.so"
    library.write_bytes(b"library")
    data = tmp_path / "espeak-ng-data"
    data.mkdir()

    fake_kokoro = ModuleType("kokoro")
    fake_torch = ModuleType("torch")
    fake_misaki = ModuleType("misaki")
    fake_misaki.__path__ = []
    fake_misaki_zh = ModuleType("misaki.zh")
    fake_misaki.zh = fake_misaki_zh
    fake_loader = ModuleType("espeakng_loader")
    fake_loader.get_library_path = lambda: str(library)
    fake_loader.get_data_path = lambda: str(data)
    for name, mod in {
        "kokoro": fake_kokoro,
        "torch": fake_torch,
        "misaki": fake_misaki,
        "misaki.zh": fake_misaki_zh,
        "espeakng_loader": fake_loader,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(kokoro_provider.shutil, "which", lambda _name: None)

    ok, message = KokoroProvider().health_check()

    assert ok is True
    assert "bundled espeak-ng" in message


def test_bundled_espeak_status_rejects_missing_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "espeak-ng-data"
    data.mkdir()
    fake_loader = ModuleType("espeakng_loader")
    fake_loader.get_library_path = lambda: str(tmp_path / "missing.so")
    fake_loader.get_data_path = lambda: str(data)
    monkeypatch.setitem(sys.modules, "espeakng_loader", fake_loader)

    ok, message = kokoro_provider._bundled_espeak_status()

    assert ok is False
    assert "library not found" in message


def test_materialize_downloaded_asset_prefers_hardlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "cache" / "model.pth"
    source.parent.mkdir()
    source.write_bytes(b"weights")
    destination = tmp_path / "models" / "model.pth"

    def fail_copy(*_args, **_kwargs):
        raise AssertionError("copy2 should not be used when hardlink works")

    monkeypatch.setattr(kokoro_provider.shutil, "copy2", fail_copy)
    KokoroProvider._materialize_downloaded_asset(source, destination)

    assert destination.read_bytes() == b"weights"
    assert destination.samefile(source)


def test_materialize_downloaded_asset_falls_back_to_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "cache" / "af_bella.pt"
    source.parent.mkdir()
    source.write_bytes(b"voice")
    destination = tmp_path / "models" / "voices" / "af_bella.pt"
    original_copy2 = kokoro_provider.shutil.copy2
    copy_calls: list[tuple[Path, Path]] = []

    def fail_link(_source, _destination):
        raise OSError("hardlink unavailable")

    def fake_copy(source_arg, destination_arg):
        copy_calls.append((Path(source_arg), Path(destination_arg)))
        return original_copy2(source_arg, destination_arg)

    monkeypatch.setattr(kokoro_provider.os, "link", fail_link)
    monkeypatch.setattr(kokoro_provider.shutil, "copy2", fake_copy)
    KokoroProvider._materialize_downloaded_asset(source, destination)

    assert destination.read_bytes() == b"voice"
    assert copy_calls == [(source.resolve(), destination)]
    assert not destination.samefile(source)


def test_model_scan_requires_every_published_voice(tmp_path: Path) -> None:
    model_id = "hexgrad/Kokoro-82M-v1.1-zh"
    model_dir = tmp_path / "Kokoro-82M-v1.1-zh"
    voices_dir = model_dir / "voices"
    voices_dir.mkdir(parents=True)
    (model_dir / "model.pth").write_bytes(b"model")
    (model_dir / "config.json").write_bytes(b"config")
    for voice in kokoro_manifest._KOKORO_82M_V11_ZH_PRESET_VOICES[:-1]:
        (voices_dir / f"{voice}.pt").write_bytes(b"voice")
    rule = kokoro_manifest.model_scan_rules(tmp_path)[("tts", "kokoro")]

    assert rule.local_path_for(model_id) is None

    last_voice = kokoro_manifest._KOKORO_82M_V11_ZH_PRESET_VOICES[-1]
    (voices_dir / f"{last_voice}.pt").write_bytes(b"voice")

    assert rule.local_path_for(model_id) == model_dir
    assert rule.cache_kinds == ()


@pytest.mark.parametrize(
    ("model_id", "target_name", "model_file", "voice_names"),
    [
        ("hexgrad/Kokoro-82M", "Kokoro-82M", "kokoro-v1_0.pth", ("af_bella", "am_michael")),
        (
            "hexgrad/Kokoro-82M-v1.1-zh",
            "Kokoro-82M-v1.1-zh",
            "kokoro-v1_1-zh.pth",
            ("af_maple", "zf_001"),
        ),
    ],
)
def test_download_model_materializes_native_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    target_name: str,
    model_file: str,
    voice_names: tuple[str, ...],
) -> None:
    target_dir = tmp_path / "models" / "tts_kokoro" / target_name
    monkeypatch.setattr(kokoro_provider, "kokoro_model_dir", lambda _model: target_dir)

    original_spec = kokoro_provider._PUBLISHED_ASSETS[model_id]
    monkeypatch.setitem(
        kokoro_provider._PUBLISHED_ASSETS,
        model_id,
        {
            **original_spec,
            "voices_files": tuple(f"voices/{voice}.pt" for voice in voice_names),
            "voices": voice_names,
        },
    )

    cache_dir = tmp_path / "hf-cache"
    calls: list[tuple[str, str]] = []

    def fake_hf_hub_download(*, repo_id: str, filename: str) -> str:
        calls.append((repo_id, filename))
        path = cache_dir / repo_id.replace("/", "--") / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename == "config.json":
            path.write_text('{"vocab": {}}', encoding="utf-8")
        else:
            path.write_bytes(filename.encode("utf-8"))
        return str(path)

    fake_hf_module = ModuleType("huggingface_hub")
    fake_hf_module.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_module)

    KokoroProvider().download_model(model=model_id)

    assert (target_dir / "config.json").read_text(encoding="utf-8") == '{"vocab": {}}'
    assert (target_dir / "model.pth").read_bytes() == model_file.encode("utf-8")
    for voice in voice_names:
        assert (target_dir / "voices" / f"{voice}.pt").read_bytes() == (
            f"voices/{voice}.pt".encode("utf-8")
        )
    assert (model_id, "config.json") in calls
    assert (model_id, model_file) in calls
    assert (model_id, f"voices/{voice_names[0]}.pt") in calls


def test_download_model_falls_back_to_direct_resolve_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_dir = tmp_path / "models" / "tts_kokoro" / "Kokoro-82M"
    monkeypatch.setattr(kokoro_provider, "kokoro_model_dir", lambda _model: target_dir)
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example")

    original_spec = kokoro_provider._PUBLISHED_ASSETS["hexgrad/Kokoro-82M"]
    monkeypatch.setitem(
        kokoro_provider._PUBLISHED_ASSETS,
        "hexgrad/Kokoro-82M",
        {
            **original_spec,
            "voices_files": ("voices/af_bella.pt",),
            "voices": ("af_bella",),
        },
    )

    hub_calls: list[tuple[str, str]] = []

    def fake_hf_hub_download(*, repo_id: str, filename: str) -> str:
        hub_calls.append((repo_id, filename))
        raise RuntimeError("metadata lookup failed")

    fake_hf_module = ModuleType("huggingface_hub")
    fake_hf_module.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_module)

    urls: list[str] = []

    class FakeResponse(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()
            return False

    def fake_urlopen(request, *, timeout):
        del timeout
        urls.append(request.full_url)
        return FakeResponse(request.full_url.rsplit("/", 1)[-1].encode("utf-8"))

    monkeypatch.setattr(kokoro_provider.urllib.request, "urlopen", fake_urlopen)

    KokoroProvider().download_model(model="hexgrad/Kokoro-82M")

    assert (target_dir / "config.json").read_bytes() == b"config.json"
    assert (target_dir / "model.pth").read_bytes() == b"kokoro-v1_0.pth"
    assert (target_dir / "voices" / "af_bella.pt").read_bytes() == b"af_bella.pt"
    assert ("hexgrad/Kokoro-82M", "config.json") in hub_calls
    assert "https://hf-mirror.example/hexgrad/Kokoro-82M/resolve/main/config.json" in urls
    assert "https://hf-mirror.example/hexgrad/Kokoro-82M/resolve/main/voices/af_bella.pt" in urls


def test_direct_download_resumes_partial_file_after_tls_eof(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    destination = tmp_path / "voice.pt"
    requests = []

    class InterruptedResponse(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()
            return False

        def read(self, size=-1):
            if self.tell() == 0:
                return super().read(3)
            raise ssl.SSLEOFError("connection closed")

    class ResumedResponse(io.BytesIO):
        status = 206

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()
            return False

    def fake_urlopen(request, *, timeout):
        del timeout
        requests.append(request)
        if len(requests) == 1:
            return InterruptedResponse(b"abcdef")
        assert request.get_header("Range") == "bytes=3-"
        return ResumedResponse(b"def")

    monkeypatch.setattr(kokoro_provider.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(kokoro_provider.time, "sleep", lambda _seconds: None)

    KokoroProvider._download_hf_asset_direct(
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        filename="voices/zf_008.pt",
        destination=destination,
        hub_exc=RuntimeError("metadata failed"),
        label="voice",
    )

    assert destination.read_bytes() == b"abcdef"
    assert not destination.with_name("voice.pt.part").exists()


def test_zh_pipeline_receives_english_callable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    created: list[dict] = []

    class FakeKPipeline:
        def __init__(self, **kwargs):
            created.append(kwargs)

    class FakeEspeakG2P:
        def __init__(self, language: str):
            self.language = language

        def __call__(self, text: str):
            return f"EN:{text}", None

    fake_kokoro = ModuleType("kokoro")
    fake_kokoro.KPipeline = FakeKPipeline
    fake_misaki = ModuleType("misaki")
    fake_espeak = ModuleType("misaki.espeak")
    fake_espeak.EspeakG2P = FakeEspeakG2P
    fake_misaki.espeak = fake_espeak
    fake_jieba = ModuleType("jieba")
    fake_jieba.setLogLevel = lambda _level: None
    for name, mod in {
        "kokoro": fake_kokoro,
        "misaki": fake_misaki,
        "misaki.espeak": fake_espeak,
        "jieba": fake_jieba,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    engine = _NativeKokoroEngine(
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        model=object(),
        voices_dir=tmp_path,
    )
    pipeline = KokoroProvider._pipeline_for(engine, lang_code="z")

    assert isinstance(pipeline, FakeKPipeline)
    assert created[0]["lang_code"] == "z"
    assert created[0]["en_callable"]("Hello") == "EN:Hello"


def test_load_engine_filters_known_upstream_warnings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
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

    fake_kokoro = ModuleType("kokoro")
    fake_kokoro.KModel = FakeKModel
    fake_torch = ModuleType("torch")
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


def test_missing_model_reports_declared_pull_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    model = runtime.RUNTIME.provider_metadata("tts", "kokoro")["default_model"]
    expected_argv = [*MODELS_PULL.argv(provider="kokoro", model=model), ENVELOPE_ERROR_FLAG]
    requested: list[dict] = []

    class Declared:
        @staticmethod
        def argv(**values) -> list[str]:
            requested.append(values)
            return [*MODELS_PULL.argv(**values), ENVELOPE_ERROR_FLAG]

    monkeypatch.setattr(kokoro_provider, "MODELS_PULL", Declared)
    monkeypatch.setattr(kokoro_provider, "kokoro_model_dir", lambda _model: tmp_path / "absent")

    with pytest.raises(InvalidArgumentError) as error:
        KokoroProvider().preload(model=model, device="cpu", load_options={})

    hint = str(error.value).split("`")[1]
    assert requested == [{"provider": "kokoro", "model": model}]
    assert hint == " ".join(expected_argv)
    assert cli.build_cli().parser.parse_args(shlex.split(hint)).model == model
