#!/usr/bin/env bash
# Validate PortAudio headers on local hosts and verify FishSpeech deps after install.

portaudio_header_available() {
  local default_include_dir include_dir
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists portaudio-2.0; then
    return 0
  fi
  if [[ -n "${CPATH:-}" ]]; then
    local cpath_entries
    IFS=: read -r -a cpath_entries <<< "${CPATH}"
    for include_dir in "${cpath_entries[@]}"; do
      [[ -f "${include_dir}/portaudio.h" ]] && return 0
    done
  fi
  for default_include_dir in /usr/include /usr/local/include /opt/homebrew/include /opt/local/include; do
    [[ -f "${default_include_dir}/portaudio.h" ]] && return 0
  done
  return 1
}

runtime_validate_host() {
  portaudio_header_available && return 0
  cat >&2 <<'EOF'
error: PortAudio headers not found; PyAudio will fail to build.

FishSpeech depends on PyAudio, which needs portaudio.h. Install one of:
  Ubuntu / Debian: sudo apt-get install -y portaudio19-dev
  RHEL / Fedora:   sudo dnf install -y portaudio-devel
  Arch Linux:      sudo pacman -S portaudio
  macOS:           brew install portaudio pkg-config

For a non-standard prefix, set CPATH, LIBRARY_PATH, or PKG_CONFIG_PATH.
EOF
  return 64
}

runtime_after_deps() {
  installer_python "${RUNTIME_DEPS_HOOK_DIR}/post_deps.py"
}
