#!/usr/bin/env bash
# Install the Kokoro-82M native TTS runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="tts-kokoro"

RUNTIME_PROFILES=(cpu cuda apple-silicon)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.13"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu124"
RUNTIME_CUDA_TAGS=(cu124 cu126)

RUNTIME_LAUNCHERS=(
  synthesize synthesize
  synthesize-segments synthesize-segments
  design design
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
  if [[ "${PROFILE}" == "cpu" ]]; then
    installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" \
      "torch==2.6.0" || return $?
  elif [[ "${PROFILE}" == "cuda" ]]; then
    installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
      "torch==2.6.0" || return $?
  else
    installer_venv_pip install "torch==2.6.0" || return $?
  fi
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" "torch==2.6.0" || return $?
}

runtime_configure_launchers() {
  RUNTIME_LAUNCHER_ENV_NAMES=(PYTORCH_ENABLE_MPS_FALLBACK)
  RUNTIME_LAUNCHER_ENV_VALUES=("${PYTORCH_ENABLE_MPS_FALLBACK:-1}")
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
