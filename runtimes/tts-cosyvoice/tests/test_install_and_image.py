"""Install-hook and image-build contracts for modoforge-tts-cosyvoice-runtime."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from urllib.parse import urldefrag

import modoforge_runtime_common
import pytest
from packaging.requirements import Requirement

RUNTIME_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RUNTIME_DIR.parents[1]
_PKG_COMMON = Path(modoforge_runtime_common.__file__).resolve().parents[2]
COMMON_ROOT = _PKG_COMMON if (_PKG_COMMON / "scripts").is_dir() else REPO_ROOT / "runtime-common"
PYPROJECT = RUNTIME_DIR / "pyproject.toml"
HOOKS_DIR = RUNTIME_DIR / "scripts/install/deps"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EXTRACT_DEPS = _load_script_module(
    "extract_deps", COMMON_ROOT / "scripts/install/deps/extract_deps.py",
)
_CHECK_ORT = _load_script_module(
    "check_onnxruntime", HOOKS_DIR / "check_onnxruntime.py",
)


@pytest.mark.parametrize("failure", ["CosyVoice", "Matcha-TTS", "none"])
def test_checkout_failure_stops_source_preparation(failure: str) -> None:
    result = subprocess.run(
        [
            "bash",
            "-euc",
            """
            RUNTIME_DEPS_HOOK_DIR="$1"
            INSTALL_DIR=/unused
            THIRD_PARTY_DIR=/unused
            failure="$2"
            source "$RUNTIME_DEPS_HOOK_DIR/deps.sh"
            installer_checkout_source() {
                echo "${2##*/}"
                if [[ "${2##*/}" == "$failure" ]]; then return 42; fi
            }
            runtime_prepare_sources || exit $?
            """,
            "test",
            str(HOOKS_DIR),
            failure,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == (0 if failure == "none" else 42), result.stderr
    expected = ["CosyVoice"] if failure == "CosyVoice" else ["CosyVoice", "Matcha-TTS"]
    assert result.stdout.splitlines() == expected


@pytest.mark.parametrize(
    ("profile", "cuda_tag"),
    [
        ("cpu", ""),
        ("apple-silicon", ""),
        ("cuda", "cu118"),
        ("cuda", "cu121"),
        ("deepspeed", "cu118"),
        ("deepspeed", "cu121"),
    ],
)
@pytest.mark.parametrize(
    ("sys_platform", "platform_machine"),
    [
        ("linux", "x86_64"),
        ("linux", "aarch64"),
        ("darwin", "arm64"),
        ("win32", "AMD64"),
    ],
)
@pytest.mark.parametrize("python_version", ["3.10", "3.11"])
def test_onnxruntime_variant_selection(
    profile: str,
    cuda_tag: str,
    sys_platform: str,
    platform_machine: str,
    python_version: str,
) -> None:
    metadata = _EXTRACT_DEPS.extract_metadata(
        PYPROJECT, profile=profile, cuda_tag=cuda_tag,
    )
    env = {
        "sys_platform": sys_platform,
        "platform_machine": platform_machine,
        "python_version": python_version,
    }
    matched = [
        req
        for req in map(Requirement, metadata["requirements"])
        if req.name in {"onnxruntime", "onnxruntime-gpu"}
        and (req.marker is None or req.marker.evaluate(env))
    ]
    assert len(matched) == 1
    selected = matched[0]
    is_linux_x86_64 = sys_platform == "linux" and platform_machine == "x86_64"
    if cuda_tag == "cu121" and is_linux_x86_64:
        assert selected.name == "onnxruntime-gpu"
        assert selected.url is not None
        assert selected.url.startswith("https://aiinfra.pkgs.visualstudio.com/")
        assert f"cp{python_version.replace('.', '')}" in selected.url
        assert re.search(r"#sha256=[0-9a-f]{64}$", selected.url)
    elif cuda_tag == "cu118" and is_linux_x86_64:
        assert selected.name == "onnxruntime-gpu"
        assert str(selected.specifier) == "==1.18.0"
        assert selected.url is None
    else:
        assert selected.name == "onnxruntime"
        assert str(selected.specifier) == "==1.18.0"
        assert selected.url is None


@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_image_onnxruntime_requirements(tmp_path: Path, profile: str) -> None:
    subprocess.check_output(
        [
            sys.executable,
            str(COMMON_ROOT / "scripts/build_runtime_image.py"),
            "--repo",
            str(REPO_ROOT),
            "--runtime",
            "tts-cosyvoice",
            "--profile",
            profile,
            "--platform",
            "linux/amd64",
            "--staging-dir",
            str(tmp_path),
            "--dry-run",
        ],
        text=True,
    )
    deps = next(tmp_path.glob("tts-cosyvoice/*/deps-input"))
    ort = [
        line
        for line in (deps / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.startswith("onnxruntime")
    ]
    if profile == "cpu":
        assert ort == ["onnxruntime==1.18.0"]
    else:
        gpu = [line for line in ort if line.startswith("onnxruntime-gpu")]
        cpu = [line for line in ort if line.startswith("onnxruntime==")]
        assert len(gpu) == 2
        assert all(line.startswith("onnxruntime-gpu @ https://") for line in gpu)
        assert cpu == [
            "onnxruntime==1.18.0; sys_platform != 'linux' or platform_machine != 'x86_64'"
        ]


def test_check_onnxruntime_switching(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    cp310_req = Requirement(data["project"]["optional-dependencies"]["onnxruntime-cu121"][0])
    assert cp310_req.url is not None
    cp310_url, cp310_fragment = urldefrag(cp310_req.url)
    cp310_sha = cp310_fragment.removeprefix("sha256=")

    linux_cp310 = {
        "sys_platform": "linux",
        "platform_machine": "x86_64",
        "python_version": "3.10",
        "python_full_version": "3.10.14",
    }

    class _FakeDist:
        def __init__(self, direct_url: dict | None) -> None:
            self._direct_url = direct_url

        def read_text(self, name: str) -> str | None:
            assert name == "direct_url.json"
            return json.dumps(self._direct_url) if self._direct_url is not None else None

    cu121_origin = {
        "url": cp310_url,
        "archive_info": {"hashes": {"sha256": cp310_sha}},
    }

    # cpu extra never triggers an onnxruntime-gpu reinstall.
    monkeypatch.setattr(_CHECK_ORT, "distribution", lambda _name: _FakeDist(cu121_origin))
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cpu"], environment=linux_cp310) == 0
    assert capsys.readouterr().out == ""

    # cu118 -> cu121 reinstalls Microsoft CUDA 12 wheel.
    monkeypatch.setattr(_CHECK_ORT, "distribution", lambda _name: _FakeDist(None))
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu121"], environment=linux_cp310) == 0
    reinstall = Requirement(capsys.readouterr().out.strip())
    assert reinstall.name == "onnxruntime-gpu"
    assert reinstall.url == cp310_req.url

    # cu121 already installed is a no-op.
    monkeypatch.setattr(_CHECK_ORT, "distribution", lambda _name: _FakeDist(cu121_origin))
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu121"], environment=linux_cp310) == 0
    assert capsys.readouterr().out == ""

    # cu121 -> cu118 reinstalls PyPI CUDA 11 wheel.
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu118"], environment=linux_cp310) == 0
    reinstall = Requirement(capsys.readouterr().out.strip())
    assert reinstall.name == "onnxruntime-gpu"
    assert str(reinstall.specifier) == "==1.18.0"
    assert reinstall.url is None

    # cu118 already installed is a no-op.
    monkeypatch.setattr(_CHECK_ORT, "distribution", lambda _name: _FakeDist(None))
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu118"], environment=linux_cp310) == 0
    assert capsys.readouterr().out == ""

    # Missing onnxruntime-gpu distribution is a no-op.
    def raise_missing(name: str):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(_CHECK_ORT, "distribution", raise_missing)
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu121"], environment=linux_cp310) == 0
    assert capsys.readouterr().out == ""

    # Same wheel URL with mismatched sha256 triggers reinstall.
    wrong_sha_origin = {
        "url": cp310_url,
        "archive_info": {"hashes": {"sha256": "0" * 64}},
    }
    monkeypatch.setattr(_CHECK_ORT, "distribution", lambda _name: _FakeDist(wrong_sha_origin))
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu121"], environment=linux_cp310) == 0
    reinstall = Requirement(capsys.readouterr().out.strip())
    assert reinstall.url == cp310_req.url

    # Non-linux/x86_64 host filters out onnxruntime-gpu requirements entirely.
    macos_arm64 = {
        "sys_platform": "darwin",
        "platform_machine": "arm64",
        "python_version": "3.10",
        "python_full_version": "3.10.14",
    }
    assert _CHECK_ORT.main(str(PYPROJECT), ["onnxruntime-cu121"], environment=macos_arm64) == 0
    assert capsys.readouterr().out == ""
