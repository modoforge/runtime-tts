#!/usr/bin/env bash
# Install pinned CosyVoice and Matcha-TTS sources used directly at runtime.
runtime_image_install_dependencies() {
  image_apt_install_build build-essential
  image_require_cpp_compiler
  image_pip_install "setuptools<81"
  image_checkout \
    "https://github.com/FunAudioLLM/CosyVoice.git" \
    "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc" \
    "/opt/runtime/third_party/CosyVoice"
  image_checkout \
    "https://github.com/shivammehta25/Matcha-TTS.git" \
    "v0.0.7" \
    "/opt/runtime/third_party/Matcha-TTS"
  image_pip_install --no-build-isolation "openai-whisper==20231117"
}
