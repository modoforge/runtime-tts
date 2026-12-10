#!/usr/bin/env bash
# Install the CosyVoice runtime and pinned upstream sources.

set -euo pipefail

RUNTIME_NAME="tts-cosyvoice"

RUNTIME_PROFILES=(cpu cuda apple-silicon deepspeed)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.12"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.10}"
RUNTIME_PYTHON_HINT_MESSAGE="Please install Python 3.10 or 3.11, or set PYTHON_BIN explicitly."

RUNTIME_DEFAULT_CUDA_TAG="cu121"
RUNTIME_CUDA_TAGS=(cu118 cu121)
RUNTIME_CUDA_PROFILES=(cuda deepspeed)
RUNTIME_PREPARE_SOURCES_AFTER_DEPENDENCIES=1

RUNTIME_LAUNCHERS=(
  synthesize synthesize
  synthesize-segments synthesize-segments
  clone clone
  voice-convert voice-convert
  doctor doctor
  server server
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

COSYVOICE_REPO="${COSYVOICE_REPO:-https://github.com/FunAudioLLM/CosyVoice}"
COSYVOICE_REF="${COSYVOICE_REF:-074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc}"
MATCHA_REPO="${MATCHA_REPO:-https://github.com/shivammehta25/Matcha-TTS}"
MATCHA_TTS_REF="${MATCHA_TTS_REF:-v0.0.7}"

runtime_validate_profile() {
  if [[ "${PROFILE}" == "deepspeed" && "$(uname -s)" != "Linux" ]]; then
    echo "deepspeed profile is Linux-only" >&2
    return 64
  fi
}

runtime_prepare_sources() {
  COSYVOICE_DIR="${THIRD_PARTY_DIR}/CosyVoice"
  MATCHA_DIR="${THIRD_PARTY_DIR}/Matcha-TTS"
  installer_checkout_source "${COSYVOICE_REPO}" "${COSYVOICE_DIR}" "${COSYVOICE_REF}" true true
  installer_checkout_source "${MATCHA_REPO}" "${MATCHA_DIR}" "${MATCHA_TTS_REF}" false true
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel "setuptools<81" || return $?
  case "${PROFILE}" in
    cuda|deepspeed)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
        "torch==2.3.1" "torchaudio==2.3.1" "torchvision==0.18.1" || return $?
      ;;
  esac
  installer_venv_pip install --no-build-isolation "openai-whisper==20231117" || return $?
  if [[ "${PROFILE}" == "deepspeed" ]]; then
    installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[deepspeed]" \
      "torch==2.3.1" "torchaudio==2.3.1" || return $?
  else
    installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
      "torch==2.3.1" "torchaudio==2.3.1" || return $?
  fi
}

runtime_configure_launchers() {
  RUNTIME_LAUNCHER_ENV_NAMES=(MODOFORGE_TTS_COSYVOICE_THIRD_PARTY)
  RUNTIME_LAUNCHER_ENV_VALUES=("${THIRD_PARTY_DIR}")
}

runtime_manifest_extra_json() {
  INSTALLER_THIRD_PARTY="${THIRD_PARTY_DIR}" "${VENV_PY}" - <<'PY'
import json, os
print(json.dumps({"thirdParty": os.environ["INSTALLER_THIRD_PARTY"]}))
PY
}

runtime_print_summary_extra() {
  echo "  third-party: ${THIRD_PARTY_DIR}"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
