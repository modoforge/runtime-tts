"""Every TTS runtime in this repository against the shared TTS protocol."""

from __future__ import annotations

import importlib
import inspect
import shlex
import sys
from pathlib import Path
from types import ModuleType

import pytest
from modoforge_runtime_common.errors import InvalidArgumentError, MissingDependencyError
from modoforge_runtime_protocol.commands import (
    ENVELOPE_ERROR_FLAG,
    MODELS_PREFETCH,
    MODELS_PULL,
)
from modoforge_runtime_protocol.tts import CLONE, DESIGN, SpeechOptions

RUNTIME_DIRS = sorted(path for path in (Path(__file__).resolve().parents[1] / "runtimes").iterdir() if path.is_dir())


def _param(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(runtime_dir / "src"))
    return importlib.import_module(f"modoforge_{runtime_dir.name.replace('-', '_')}_runtime.param")


def _modoforge_sources(param) -> set[str]:
    return {
        token.partition(".")[2]
        for spec in param.PARAMS.values()
        for token in spec.request_sources
        if token.startswith("modoforge.")
    }


def _command_keys(param, name: str) -> dict[str, bool]:
    command = param.COMMANDS.get(name)
    return {parameter.key: parameter.required for parameter in command.parameters} if command else {}


@pytest.mark.parametrize("runtime_dir", RUNTIME_DIRS, ids=lambda path: path.name)
def test_runtime_takes_the_output_option_from_the_modoforge_section(
    runtime_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "output" in _modoforge_sources(_param(runtime_dir, monkeypatch))


def test_every_shared_speech_option_is_offered_by_some_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    offered = set().union(*(_modoforge_sources(_param(path, monkeypatch)) for path in RUNTIME_DIRS))

    assert set(SpeechOptions.__annotations__) <= offered


@pytest.mark.parametrize(("command", "name"), [(CLONE, "clone"), (DESIGN, "design")])
def test_runtime_commands_take_the_shared_flags(command, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    runtimes = {
        path.name: keys
        for path in RUNTIME_DIRS
        if (keys := _command_keys(_param(path, monkeypatch), name))
    }
    required = {flag.name[2:] for flag in command.flags if flag.required}
    shared = {flag.name[2:] for flag in command.flags}

    assert runtimes
    for runtime, keys in runtimes.items():
        assert required <= {key for key, is_required in keys.items() if is_required}, runtime
    assert shared <= set().union(*runtimes.values())


# --- models pull / models prefetch -------------------------------------------------------------


def _download_parameters(runtime_dir: Path) -> tuple[str, ...]:
    return ("model", "progress") if runtime_dir.name == "tts-kokoro" else ("model",)


def _downloading_cli(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch, error: Exception | None = None):
    """The runtime's CLI over a provider that records downloads and accepts nothing but the declared arguments."""
    monkeypatch.syspath_prepend(str(runtime_dir / "src"))
    package = f"modoforge_{runtime_dir.name.replace('-', '_')}_runtime"
    cli, providers, device, runtime = (
        importlib.import_module(f"{package}.{name}") for name in ("cli", "providers", "device", "runtime")
    )
    (kind, provider), = runtime.RUNTIME.provider_identities()
    downloaded: list[str] = []

    def record(model: str, progress=None) -> None:
        downloaded.append(model)
        if error is not None:
            raise error
        if progress is not None:
            progress("asset stored")

    class Recorder:
        if "progress" in _download_parameters(runtime_dir):
            def download_model(self, *, model, progress):
                record(model, progress)
        else:
            def download_model(self, *, model):
                record(model)

    def no_device(requested):
        raise AssertionError("a model download resolved a device")

    monkeypatch.setitem(providers._TTS_PROVIDERS, provider, Recorder)
    monkeypatch.setattr(device, "resolve_device", no_device)
    return cli, runtime.RUNTIME, kind, provider, downloaded


@pytest.mark.parametrize("runtime_dir", RUNTIME_DIRS, ids=lambda path: path.name)
def test_runtime_downloads_through_the_declared_model_commands(
    runtime_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    cli, runtime, kind, provider, downloaded = _downloading_cli(runtime_dir, monkeypatch)
    default = runtime.provider_metadata(kind, provider)["default_model"]
    pull = MODELS_PULL.argv(kind=kind, provider=provider, model=default)

    assert cli.main(pull) == 0
    assert cli.main(MODELS_PREFETCH.argv()) == 0
    assert downloaded == [default, default]
    assert cli.main(MODELS_PREFETCH.argv(kind=kind, provider=provider, all=True)) == 0
    assert downloaded[2:] == list(runtime.model_ids(kind, provider))

    lines = capsys.readouterr().out.splitlines()
    assert f"  providers {kind}:{provider}" in lines and f"[1/1] {provider}" in lines
    assert ("  detail   asset stored" in lines) == ("progress" in _download_parameters(runtime_dir))
    parser = cli.build_cli().parser
    assert not hasattr(parser.parse_args(pull), "device")
    for removed in (
        [*pull, "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--device", "cpu"],
        [*MODELS_PREFETCH.argv(), "--providers", provider],
        [*MODELS_PREFETCH.argv(), "--model", default],
    ):
        with pytest.raises(SystemExit) as exit_info:
            parser.parse_args(removed)
        assert exit_info.value.code == 2
        assert f"unrecognized arguments: {removed[-2]}" in capsys.readouterr().err


@pytest.mark.parametrize("runtime_dir", RUNTIME_DIRS, ids=lambda path: path.name)
def test_runtime_prefetch_fails_when_a_download_fails(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli, _runtime, _kind, _provider, downloaded = _downloading_cli(
        runtime_dir, monkeypatch, error=MissingDependencyError("extra is absent"),
    )

    assert cli.main(MODELS_PREFETCH.argv()) == 10
    assert len(downloaded) == 1


@pytest.mark.parametrize("runtime_dir", RUNTIME_DIRS, ids=lambda path: path.name)
def test_providers_download_a_model_without_a_device(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(runtime_dir / "src"))
    package = f"modoforge_{runtime_dir.name.replace('-', '_')}_runtime"
    providers = importlib.import_module(f"{package}.providers")
    base = importlib.import_module(f"{package}.providers.base")

    for provider in (base.TTSRuntimeProvider, *providers._TTS_PROVIDERS.values()):
        parameters = tuple(inspect.signature(provider.download_model).parameters)
        assert parameters[1:] == _download_parameters(runtime_dir), provider


def _stub_modules(monkeypatch: pytest.MonkeyPatch, **attributes: tuple[str, ...]) -> None:
    for name, names in attributes.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:depth]), ModuleType(".".join(parts[:depth])))
        for attribute in names:
            setattr(sys.modules[name], attribute, object())


def _missing_cosyvoice(module, model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_modules(monkeypatch, **{"cosyvoice.cli.cosyvoice": ("AutoModel",)})
    module.CosyVoiceProvider()._load_engine(
        model=model, device="cpu", load_jit=False, load_trt=False, load_vllm=False, fp16=None, trt_concurrent=1,
    )


def _missing_fishspeech(module, model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_modules(monkeypatch, **{
        "torch": (),
        "fish_speech.inference_engine": ("TTSInferenceEngine",),
        "fish_speech.models.dac.inference": ("load_model",),
        "fish_speech.models.text2semantic.inference": ("launch_thread_safe_queue",),
    })
    module.FishSpeechProvider()._load_engine(
        model=model, device="cpu", precision_kind="float32", compile_flag=False, decoder_config_name="modded_dac_vq",
    )


MISSING_MODEL = {
    "tts-cosyvoice": ("cosyvoice", "cosyvoice_models_dir", _missing_cosyvoice),
    "tts-fishspeech": ("engine", "fishspeech_model_dir", _missing_fishspeech),
    "tts-indextts": ("engine", "indextts_model_dir", lambda module, model, _: module.IndexTTSProvider._resolve_model_dir(model)),
    "tts-kokoro": ("kokoro", "kokoro_model_dir", lambda module, model, _: module.KokoroProvider()._resolve_assets(model)),
    "tts-qwen": ("qwen", "qwen_model_dir", lambda module, model, _: module.QwenProvider().inspect_model(model=model, device="cpu")),
}


@pytest.mark.parametrize("runtime_dir", [path for path in RUNTIME_DIRS if path.name in MISSING_MODEL], ids=lambda path: path.name)
def test_a_missing_model_is_reported_with_the_declared_pull_command(
    runtime_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(runtime_dir / "src"))
    package = f"modoforge_{runtime_dir.name.replace('-', '_')}_runtime"
    module_name, directory, trigger = MISSING_MODEL[runtime_dir.name]
    module = importlib.import_module(f"{package}.providers.{module_name}")
    runtime = importlib.import_module(f"{package}.runtime").RUNTIME
    (kind, provider), = runtime.provider_identities()
    model = runtime.provider_metadata(kind, provider)["default_model"]
    requested: list[dict] = []

    class Declared:
        @staticmethod
        def argv(**values) -> list[str]:
            requested.append(values)
            return [*MODELS_PULL.argv(**values), ENVELOPE_ERROR_FLAG]

    monkeypatch.setattr(module, "MODELS_PULL", Declared)
    monkeypatch.setattr(module, directory, lambda *_model: tmp_path / "absent")

    with pytest.raises(InvalidArgumentError) as error:
        trigger(module, model, monkeypatch)

    hint = str(error.value).split("`")[1]
    assert requested == [{"provider": provider, "model": model}]
    assert hint == " ".join(Declared.argv(**requested[0]))
    cli = importlib.import_module(f"{package}.cli")
    assert cli.build_cli().parser.parse_args(shlex.split(hint)).model == model
