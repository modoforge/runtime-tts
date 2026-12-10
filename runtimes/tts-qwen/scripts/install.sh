#!/usr/bin/env bash
# Install the Qwen3-TTS runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="tts-qwen"

RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu124"
RUNTIME_CUDA_TAGS=(cu124 cu128)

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

FLASH_ATTN_PACKAGE="${FLASH_ATTN_PACKAGE:-flash-attn==2.7.4.post1}"

print_flash_attn_cuda_hint() {
  cat >&2 <<'EOF'
================================================================
flash-attn requires the CUDA toolkit compiler (nvcc), not only the
PyTorch CUDA wheel or NVIDIA driver runtime.

Install a CUDA toolkit that matches the selected PyTorch CUDA tag,
make nvcc available on PATH, or set CUDA_HOME explicitly. Container
builds must use an NVIDIA CUDA devel image, not a runtime image.
Linux hosts also need a C++ compiler such as g++ from build-essential.

To keep the slower manual PyTorch attention path intentionally, set
MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=1 before running this installer.
Build parallelism can be tuned with MAX_JOBS / NVCC_THREADS.
================================================================
EOF
}

install_flash_attn() {
  local flag_code
  if installer_env_flag_enabled MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN; then
    echo "skipping flash-attn installation because MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN is enabled"
    return 0
  else
    flag_code=$?
    [[ "${flag_code}" == "1" ]] || return "${flag_code}"
  fi
  installer_resolve_cuda_toolkit true true true || {
    print_flash_attn_cuda_hint
    return 64
  }
  installer_require_cpp_compiler c++ g++ clang++ || {
    print_flash_attn_cuda_hint
    return 64
  }
  echo "installing ${FLASH_ATTN_PACKAGE} with CUDA_HOME=${CUDA_HOME}"
  echo "flash-attn may compile from source if no wheel matches this Python/Torch/CUDA combination."
  installer_venv_pip install \
    "setuptools>=70.1" "packaging>=24" "ninja>=1.11" "numpy<2" "psutil>=5.9" || return $?
  FLASH_ATTENTION_FORCE_BUILD=TRUE \
    installer_venv_pip install "${FLASH_ATTN_PACKAGE}" --no-build-isolation || return $?
}

runtime_install_dependencies() {
  local torch_version="2.6.0"
  installer_venv_pip install --upgrade pip wheel || return $?
  case "${PROFILE}" in
    cpu)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" \
        "torch==2.6.0" "torchaudio==2.6.0" || return $?
      ;;
    cuda)
      [[ "${CUDA_TAG}" == "cu128" ]] && torch_version="2.7.0"
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
        "torch==${torch_version}" "torchaudio==${torch_version}" || return $?
      install_flash_attn || return $?
      ;;
  esac
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==${torch_version}" "torchaudio==${torch_version}" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
