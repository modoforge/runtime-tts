#!/usr/bin/env bash
# Install the FishSpeech TTS runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="tts-fishspeech"

RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.13"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu128"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu129)
RUNTIME_RUN_PIP_CHECK=0
FISHSPEECH_UV_VERSION="${FISHSPEECH_UV_VERSION:-0.11.15}"

RUNTIME_LAUNCHERS=(
  synthesize synthesize
  synthesize-segments synthesize-segments
  clone clone
  doctor doctor
  server server
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

portaudio_header_available() {
  local default_include_dir
  local include_dir
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists portaudio-2.0; then
    return 0
  fi
  if [[ -n "${CPATH:-}" ]]; then
    local cpath_entries
    IFS=: read -r -a cpath_entries <<< "${CPATH}"
    for include_dir in "${cpath_entries[@]}"; do
      [[ -f "${include_dir}/portaudio.h" ]] && return 0
    done
  fi
  for default_include_dir in /usr/include /usr/local/include /opt/homebrew/include /opt/local/include; do
    [[ -f "${default_include_dir}/portaudio.h" ]] && return 0
  done
  return 1
}

runtime_validate_host() {
  portaudio_header_available && return 0
  cat >&2 <<'EOF'
error: PortAudio headers not found; PyAudio will fail to build.

FishSpeech depends on PyAudio, which needs portaudio.h. Install one of:
  Ubuntu / Debian: sudo apt-get install -y portaudio19-dev
  RHEL / Fedora:   sudo dnf install -y portaudio-devel
  Arch Linux:      sudo pacman -S portaudio
  macOS:           brew install portaudio pkg-config

For a non-standard prefix, set CPATH, LIBRARY_PATH, or PKG_CONFIG_PATH.
EOF
  return 64
}

runtime_install_dependencies() {
  local tools_dir="${INSTALL_DIR}/.installer-tools/fishspeech-uv"
  local tools_python="${tools_dir}/bin/python"
  local fish_uv="${tools_dir}/bin/uv"
  local overrides_file="${INSTALL_DIR}/fishspeech-overrides.txt"
  installer_venv_pip install --upgrade pip wheel || return $?
  if [[ "${PROFILE}" == "cuda" ]]; then
    installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
      "torch==2.8.0" "torchaudio==2.8.0" || return $?
  else
    installer_venv_pip install "torch==2.8.0" "torchaudio==2.8.0" || return $?
  fi
  if [[ ! -x "${tools_python}" ]]; then
    "${PYTHON_BIN}" -m venv "${tools_dir}" || return $?
  fi
  "${tools_python}" -m pip install --disable-pip-version-check \
    "uv==${FISHSPEECH_UV_VERSION}" || return $?
  cat > "${overrides_file}" <<'EOF'
protobuf==5.29.6
wandb==0.21.4
tensorboard==2.20.0
descript-audio-codec==1.0.0
descript-audiotools==0.7.2
numpy==1.26.4
numba==0.61.2
llvmlite==0.44.0
scipy==1.15.3
torchmetrics==1.8.2
EOF
  "${fish_uv}" pip install --python "${VENV_PY}" --overrides "${overrides_file}" \
    "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" "torch==2.8.0" "torchaudio==2.8.0" || return $?
  "${VENV_PY}" - <<'PY'
from importlib.metadata import distribution
from pathlib import Path

# The upstream wheel omits the repository marker required by its DAC module's
# pyrootutils.setup_root() call. The packaged configs live under this root.
package_root = Path(distribution("fish-speech").locate_file("fish_speech"))
(package_root / ".project-root").touch()
PY
}

runtime_after_install() {
  "${VENV_PY}" - <<'PY'
import fish_speech
import torch
from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from google.protobuf import __version__ as protobuf_version

assert torch.__version__.startswith("2.8.0")
assert protobuf_version == "5.29.6"
print(
  f"verified FishSpeech inference imports with torch {torch.__version__} "
  f"and protobuf {protobuf_version}"
)
PY
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
