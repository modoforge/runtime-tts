#!/usr/bin/env bash

runtime_configure_launchers() {
  if ! installer_is_image_mode; then
    RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES=(PYTORCH_ENABLE_MPS_FALLBACK)
    RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES=("${PYTORCH_ENABLE_MPS_FALLBACK:-1}")
  fi
}
