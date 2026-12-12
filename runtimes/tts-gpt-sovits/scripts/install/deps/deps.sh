#!/usr/bin/env bash
# Checkout pinned GPT-SoVITS v4/v2Pro upstream source.

RUNTIME_PREPARE_SOURCES_PHASE=after-dependencies

UPSTREAM_REPO="${GPT_SOVITS_REPO:-https://github.com/RVC-Boss/GPT-SoVITS}"
UPSTREAM_REF="${GPT_SOVITS_REF:-20250606v2pro}"

runtime_install_extra_deps() {
  if installer_is_image_mode; then
    installer_require_cpp_compiler c++
  fi
}

runtime_prepare_sources() {
  installer_checkout_source "${UPSTREAM_REPO}" "${THIRD_PARTY_DIR}/GPT-SoVITS" "${UPSTREAM_REF}" false true
}
