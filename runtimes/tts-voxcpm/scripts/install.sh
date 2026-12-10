#!/usr/bin/env bash
# Install the VoxCPM runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="tts-voxcpm"

RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.13"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu124"
RUNTIME_CUDA_TAGS=(cu121 cu124 cu128)

RUNTIME_LAUNCHERS=(
  synthesize synthesize
  clone clone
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
  local torch_version="2.6.0"
  local torchcodec_version="0.2.1"
  if [[ "${PROFILE}" == "cuda" ]]; then
    case "${CUDA_TAG}" in
      cu121) torch_version="2.5.1"; torchcodec_version="0.1.1" ;;
      cu128) torch_version="2.7.1"; torchcodec_version="0.5" ;;
    esac
  fi
  installer_venv_pip install --upgrade pip wheel || return $?
  if [[ "${PROFILE}" == "cpu" ]]; then
    installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" \
      "torch==${torch_version}" "torchaudio==${torch_version}" \
      "torchcodec==${torchcodec_version}" || return $?
  else
    installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
      "torch==${torch_version}" "torchaudio==${torch_version}" \
      "torchcodec==${torchcodec_version}" || return $?
  fi
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==${torch_version}" "torchaudio==${torch_version}" \
    "torchcodec==${torchcodec_version}" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
