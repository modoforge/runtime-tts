#!/usr/bin/env bash
# Build PyAudio against PortAudio while retaining only its runtime library.
runtime_image_install_dependencies() {
  image_apt_install_runtime libportaudio2
  image_apt_install_build build-essential portaudio19-dev
}