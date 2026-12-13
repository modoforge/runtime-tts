"""Install-hook and image-build contracts for modoforge-tts-qwen-runtime."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import modoforge_runtime_common
import pytest

RUNTIME_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RUNTIME_DIR.parents[1]
_PKG_COMMON = Path(modoforge_runtime_common.__file__).resolve().parents[2]
COMMON_ROOT = _PKG_COMMON if (_PKG_COMMON / "scripts").is_dir() else REPO_ROOT / "runtime-common"
COMMON_SH = COMMON_ROOT / "scripts/install/deps/common.sh"
DEPS_SH = RUNTIME_DIR / "scripts/install/deps/deps.sh"


@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_flash_attn_image_and_hooks(tmp_path: Path, profile: str) -> None:
    command = subprocess.check_output(
        [
            sys.executable,
            str(COMMON_ROOT / "scripts/build_runtime_image.py"),
            "--repo",
            str(REPO_ROOT),
            "--runtime",
            "tts-qwen",
            "--profile",
            profile,
            "--staging-dir",
            str(tmp_path),
            "--dry-run",
        ],
        text=True,
    )
    assert "/runtime.dockerfile" in command
    assert "CUDA_TOOLKIT" not in command
    deps = next(tmp_path.glob("tts-qwen/*/deps-input"))
    requirements = (deps / "requirements.txt").read_text(encoding="utf-8").splitlines()
    flash = [line for line in requirements if line.startswith("flash-attn")]
    if profile == "cpu":
        assert not flash
    else:
        assert len(flash) == 1
        assert "cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" in flash[0]
        assert re.search(r"#sha256=[0-9a-f]{64}\b", flash[0])

    result = subprocess.check_output(
        [
            "bash",
            "-euc",
            """
            source "$1"
            INSTALL_MODE=image
            PROFILE="$2"
            RUNTIME_DEPS_HOOK_DIR="$3"
            source "$RUNTIME_DEPS_HOOK_DIR/deps.sh"
            if installer_has_function runtime_install_extra_deps; then exit 1; fi
            installer_python() { test -f "$1" && basename "$1"; }
            runtime_after_deps
            """,
            "test",
            str(COMMON_SH),
            profile,
            str(deps / "hooks"),
        ],
        text=True,
    )
    assert result.strip() == ("check_flash_attn.py" if profile == "cuda" else "")


@pytest.mark.parametrize("tag", ["cu124", "cu128"])
def test_local_cuda_keeps_source_build(tag: str) -> None:
    result = subprocess.check_output(
        [
            "bash",
            "-euc",
            """
            source "$1"
            INSTALL_MODE=local
            PROFILE=cuda
            CUDA_TAG="$2"
            FLASH_ATTN_PACKAGE=flash-attn==2.7.4.post1
            source "$3"
            installer_resolve_cuda_toolkit() { CUDA_HOME=/test; }
            installer_require_cpp_compiler() { return 0; }
            installer_pip() { echo "${FLASH_ATTENTION_FORCE_BUILD:-} $*"; }
            MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=0 runtime_install_extra_deps
            MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=1 runtime_install_extra_deps
            """,
            "test",
            str(COMMON_SH),
            tag,
            str(DEPS_SH),
        ],
        text=True,
    )
    assert result.count("TRUE install --no-build-isolation flash-attn==2.7.4.post1") == 1
    assert "skipping flash-attn installation" in result
