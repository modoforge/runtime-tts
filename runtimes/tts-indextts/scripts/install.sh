#!/usr/bin/env bash
# Install the IndexTTS runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="tts-indextts"

RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.12"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.10}"
RUNTIME_DEFAULT_CUDA_TAG="cu128"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu129)

RUNTIME_LAUNCHERS=(
  synthesize synthesize
  clone clone
  doctor doctor
  server server
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

runtime_print_python_hint() {
  cat >&2 <<'EOF'
================================================================
Please install Python 3.10 (recommended) or 3.11, then re-run this
script. Upstream IndexTTS pins numba==0.58.1, which rejects Python 3.12+.

Examples:
  Ubuntu / Debian: sudo apt-get install -y python3.10 python3.10-venv python3.10-dev
  macOS (Homebrew): brew install python@3.10
  uv: uv python install 3.10

Or set PYTHON_BIN=/abs/path/to/python3.10 before running this script.
================================================================
EOF
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  if [[ "${PROFILE}" == "cuda" ]]; then
    installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
      "torch==2.8.0" "torchaudio==2.8.0" || return $?
  else
    installer_venv_pip install "torch==2.8.0" "torchaudio==2.8.0" || return $?
  fi
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==2.8.0" "torchaudio==2.8.0" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
