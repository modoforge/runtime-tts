#!/usr/bin/env bash
# Install the GPT-SoVITS runtime and pinned upstream source.

set -euo pipefail

RUNTIME_NAME="tts-gpt-sovits"

RUNTIME_PROFILES=(cpu cuda apple-silicon)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_PYTHON_HINT_MESSAGE="Please install Python 3.10 or newer, or set PYTHON_BIN explicitly."

RUNTIME_DEFAULT_CUDA_TAG="cu124"
RUNTIME_CUDA_TAGS=(cu121 cu124 cu128)
RUNTIME_PREPARE_SOURCES_AFTER_DEPENDENCIES=1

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

UPSTREAM_REPO="${GPT_SOVITS_REPO:-https://github.com/RVC-Boss/GPT-SoVITS}"
UPSTREAM_REF="${GPT_SOVITS_REF:-20250606v2pro}"

runtime_prepare_sources() {
  SRC_DIR="${THIRD_PARTY_DIR}/GPT-SoVITS"
  PRETRAINED_DIR="${DOMAIN_MODELS_DIR}/pretrained"
  installer_checkout_source "${UPSTREAM_REPO}" "${SRC_DIR}" "${UPSTREAM_REF}" false true
}

runtime_install_dependencies() {
  local torch_version
  installer_venv_pip install --upgrade pip wheel || return $?
  case "${PROFILE}" in
    cpu|apple-silicon)
      torch_version="2.5.1"
      installer_venv_pip install \
        "torch==${torch_version}" "torchaudio==${torch_version}" || return $?
      ;;
    cuda)
      case "${CUDA_TAG}" in
        cu121|cu124) torch_version="2.5.1" ;;
        cu128) torch_version="2.7.0" ;;
      esac
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
        "torch==${torch_version}" "torchaudio==${torch_version}" || return $?
      ;;
  esac
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==${torch_version}" "torchaudio==${torch_version}" || return $?
}

runtime_configure_launchers() {
  RUNTIME_LAUNCHER_ENV_NAMES=(MODOFORGE_TTS_GPT_SOVITS_THIRD_PARTY)
  RUNTIME_LAUNCHER_ENV_VALUES=("${THIRD_PARTY_DIR}")
}

runtime_manifest_extra_json() {
  env INSTALLER_PRETRAINED="${PRETRAINED_DIR}" INSTALLER_THIRD_PARTY="${THIRD_PARTY_DIR}" "${VENV_PY}" - <<'PY'
import json, os
print(json.dumps({"pretrainedDir": os.environ["INSTALLER_PRETRAINED"], "thirdParty": os.environ["INSTALLER_THIRD_PARTY"]}))
PY
}

runtime_print_summary_extra() {
  echo "  third-party: ${THIRD_PARTY_DIR}"
  echo "  pretrained:  ${PRETRAINED_DIR}"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
