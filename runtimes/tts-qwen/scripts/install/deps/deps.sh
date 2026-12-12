#!/usr/bin/env bash
# The CUDA image installs its pinned wheel through the image-only extra.
if installer_is_image_mode; then
  runtime_after_deps() {
    if [[ "${PROFILE}" == "cuda" ]]; then
      installer_python "${RUNTIME_DEPS_HOOK_DIR}/check_flash_attn.py"
    fi
  }
  return 0
fi

# Local CUDA installs support additional Python and PyTorch combinations.

FLASH_ATTN_PACKAGE="${FLASH_ATTN_PACKAGE:-flash-attn==2.7.4.post1}"

print_flash_attn_cuda_hint() {
  cat >&2 <<'EOF'
================================================================
flash-attn requires the CUDA toolkit compiler (nvcc), not only the
PyTorch CUDA wheel or NVIDIA driver runtime.

Install a CUDA toolkit that matches the selected PyTorch CUDA tag,
make nvcc available on PATH, or set CUDA_HOME explicitly.
Linux hosts also need a C++ compiler such as g++ from build-essential.

To keep the slower manual PyTorch attention path intentionally, set
MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=1 before running this installer.
Build parallelism can be tuned with MAX_JOBS / NVCC_THREADS.
================================================================
EOF
}

runtime_install_extra_deps() {
  if [[ "${PROFILE}" != "cuda" || "${CUDA_TAG:-cpu}" == "cpu" ]]; then
    return 0
  fi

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
  installer_pip install \
    "setuptools>=70.1" "packaging>=24" "ninja>=1.11" "numpy<2" "psutil>=5.9" || return $?
  FLASH_ATTENTION_FORCE_BUILD=TRUE \
    installer_pip install --no-build-isolation "${FLASH_ATTN_PACKAGE}"
}
