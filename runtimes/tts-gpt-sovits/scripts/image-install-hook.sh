#!/usr/bin/env bash
# Install the pinned GPT-SoVITS v4/v2Pro source used directly at runtime.
runtime_image_install_dependencies() {
  image_apt_install_build build-essential cmake
  image_require_cpp_compiler
  image_checkout \
    "https://github.com/RVC-Boss/GPT-SoVITS.git" \
    "20250606v2pro" \
    "/opt/runtime/third_party/GPT-SoVITS"
}
