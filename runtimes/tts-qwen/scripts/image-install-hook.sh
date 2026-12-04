#!/usr/bin/env bash
# Build the pinned optional FlashAttention extension against the shared Torch ABI.
runtime_image_install_dependencies() {
  if [[ "${MODOFORGE_BASE_CUDA_TAG}" == "cpu" ]]; then
    return 0
  fi
  image_apt_install_build build-essential
  image_require_cpp_compiler
  image_require_cuda_toolkit
  image_pip_install \
    "setuptools>=70.1" "packaging>=24" "ninja>=1.11" "numpy<2" "psutil>=5.9"
  FLASH_ATTENTION_FORCE_BUILD=TRUE image_pip_install --no-build-isolation \
    flash-attn==2.7.4.post1
}
