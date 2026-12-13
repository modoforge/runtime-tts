"""Runtime-specific image contracts owned by the TTS repository."""

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urldefrag

import pytest

try:
    from packaging.requirements import Requirement
except ImportError:
    from pip._vendor.packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fishspeech_image_dependencies_and_profiles():
    project = ROOT / "runtimes/tts-fishspeech/pyproject.toml"
    config = tomllib.loads(project.read_text(encoding="utf-8"))["tool"]["modoforge"][
        "runtime"
    ]
    assert "libportaudio2" in config["apt"]["runtime"]
    assert {"build-essential", "portaudio19-dev"} <= set(config["apt"]["build"])
    assert {image["profile"] for image in config["images"]} == {"cpu", "cuda"}
    assert all("-ffmpeg" in image["base"] for image in config["images"])


@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_qwen_flash_attn_image(tmp_path, profile):
    command = subprocess.check_output(
        [
            sys.executable,
            "runtime-common/scripts/build_runtime_image.py",
            "--repo",
            ".",
            "--runtime",
            "tts-qwen",
            "--profile",
            profile,
            "--staging-dir",
            str(tmp_path),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
    )
    assert "/runtime.dockerfile" in command
    assert "CUDA_TOOLKIT" not in command
    deps = next(tmp_path.glob("tts-qwen/*/deps-input"))
    requirements = (deps / "requirements.txt").read_text().splitlines()
    flash = [line for line in requirements if line.startswith("flash-attn")]
    if profile == "cpu":
        assert not flash
    else:
        assert len(flash) == 1
        assert "cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" in flash[0]
        assert re.search(r"#sha256=[0-9a-f]{64}\b", flash[0])

    # Exercise the staged hooks, including the check that runs after pip.
    result = subprocess.check_output(
        [
            "bash",
            "-euc",
            """
            source runtime-common/scripts/install/deps/common.sh
            INSTALL_MODE=image
            PROFILE=$1
            RUNTIME_DEPS_HOOK_DIR=$2
            source "$RUNTIME_DEPS_HOOK_DIR/deps.sh"
            if installer_has_function runtime_install_extra_deps; then exit 1; fi
            installer_python() { test -f "$1" && basename "$1"; }
            runtime_after_deps
        """,
            "test",
            profile,
            str(deps / "hooks"),
        ],
        cwd=ROOT,
        text=True,
    )
    assert result.strip() == ("check_flash_attn.py" if profile == "cuda" else "")


@pytest.mark.parametrize("tag", ["cu124", "cu128"])
def test_qwen_local_cuda_keeps_source_build(tag):
    result = subprocess.check_output(
        [
            "bash",
            "-euc",
            """
            source runtime-common/scripts/install/deps/common.sh
            INSTALL_MODE=local
            PROFILE=cuda
            CUDA_TAG=$1
            FLASH_ATTN_PACKAGE=flash-attn==2.7.4.post1
            source runtimes/tts-qwen/scripts/install/deps/deps.sh
            installer_resolve_cuda_toolkit() { CUDA_HOME=/test; }
            installer_require_cpp_compiler() { return 0; }
            installer_pip() { echo "${FLASH_ATTENTION_FORCE_BUILD:-} $*"; }
            MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=0 runtime_install_extra_deps
            MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=1 runtime_install_extra_deps
            """,
            "test",
            tag,
        ],
        cwd=ROOT,
        text=True,
    )
    assert (
        result.count("TRUE install --no-build-isolation flash-attn==2.7.4.post1") == 1
    )
    assert "skipping flash-attn installation" in result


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
def test_cosyvoice_onnxruntime_variant_selection(
    profile, cuda_tag, sys_platform, platform_machine, python_version
):
    extract_deps = _load_module(
        "extract_deps", ROOT / "runtime-common/scripts/install/deps/extract_deps.py"
    )
    pyproject = ROOT / "runtimes/tts-cosyvoice/pyproject.toml"
    metadata = extract_deps.extract_metadata(
        pyproject, profile=profile, cuda_tag=cuda_tag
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
def test_cosyvoice_image_onnxruntime_requirements(tmp_path, profile):
    subprocess.check_output(
        [
            sys.executable,
            "runtime-common/scripts/build_runtime_image.py",
            "--repo",
            ".",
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
        cwd=ROOT,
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


def test_cosyvoice_check_onnxruntime_switching(monkeypatch, capsys):
    from pip._vendor.packaging import markers as pip_markers

    check_ort = _load_module(
        "check_onnxruntime",
        ROOT / "runtimes/tts-cosyvoice/scripts/install/deps/check_onnxruntime.py",
    )
    pyproject = ROOT / "runtimes/tts-cosyvoice/pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    cp310_req = Requirement(data["project"]["optional-dependencies"]["onnxruntime-cu121"][0])
    cp310_url, cp310_fragment = urldefrag(cp310_req.url)
    cp310_sha = cp310_fragment.removeprefix("sha256=")

    base_env = pip_markers.default_environment()
    monkeypatch.setattr(
        pip_markers,
        "default_environment",
        lambda: {
            **base_env,
            "sys_platform": "linux",
            "platform_machine": "x86_64",
            "python_version": "3.10",
            "python_full_version": "3.10.14",
        },
    )

    class _FakeDist:
        def __init__(self, direct_url):
            self._direct_url = direct_url

        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps(self._direct_url) if self._direct_url is not None else None

    cu121_origin = {
        "url": cp310_url,
        "archive_info": {"hashes": {"sha256": cp310_sha}},
    }

    # cpu extra never triggers an onnxruntime-gpu reinstall.
    monkeypatch.setattr(check_ort, "distribution", lambda _name: _FakeDist(cu121_origin))
    assert check_ort.main(str(pyproject), ["onnxruntime-cpu"]) == 0
    assert capsys.readouterr().out == ""

    # cu118 -> cu121 reinstalls Microsoft CUDA 12 wheel.
    monkeypatch.setattr(check_ort, "distribution", lambda _name: _FakeDist(None))
    assert check_ort.main(str(pyproject), ["onnxruntime-cu121"]) == 0
    reinstall = Requirement(capsys.readouterr().out.strip())
    assert reinstall.name == "onnxruntime-gpu"
    assert reinstall.url == cp310_req.url

    # cu121 already installed is a no-op.
    monkeypatch.setattr(check_ort, "distribution", lambda _name: _FakeDist(cu121_origin))
    assert check_ort.main(str(pyproject), ["onnxruntime-cu121"]) == 0
    assert capsys.readouterr().out == ""

    # cu121 -> cu118 reinstalls PyPI CUDA 11 wheel.
    assert check_ort.main(str(pyproject), ["onnxruntime-cu118"]) == 0
    reinstall = Requirement(capsys.readouterr().out.strip())
    assert reinstall.name == "onnxruntime-gpu"
    assert str(reinstall.specifier) == "==1.18.0"
    assert reinstall.url is None

    # cu118 already installed is a no-op.
    monkeypatch.setattr(check_ort, "distribution", lambda _name: _FakeDist(None))
    assert check_ort.main(str(pyproject), ["onnxruntime-cu118"]) == 0
    assert capsys.readouterr().out == ""
