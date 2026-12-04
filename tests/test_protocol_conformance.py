"""Every TTS runtime in this repository against the shared TTS protocol."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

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
