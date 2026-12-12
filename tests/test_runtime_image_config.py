"""Runtime-specific image contracts owned by the TTS repository."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
