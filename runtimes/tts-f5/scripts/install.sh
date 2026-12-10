#!/usr/bin/env bash
# Install the tts-f5 runtime into its own dedicated venv.
#
# Usage:
#   scripts/install.sh <profile>
#   scripts/install.sh <profile> <install_dir>
#   scripts/install.sh cuda --cuda cu124

set -euo pipefail

RUNTIME_NAME="tts-f5"

RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu124"
RUNTIME_CUDA_TAGS=(cu121 cu124)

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

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  if [[ "${PROFILE}" == "cuda" ]]; then
    installer_venv_pip install \
      --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
      "torch==2.5.1" "torchaudio==2.5.1" || return $?
  else
    installer_venv_pip install \
      "torch==2.5.1" "torchaudio==2.5.1" || return $?
  fi
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==2.5.1" "torchaudio==2.5.1" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
