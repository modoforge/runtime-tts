#!/usr/bin/env bash
# Install pinned CosyVoice + Matcha-TTS sources and validate build/onnxruntime setup.

RUNTIME_PREPARE_SOURCES_PHASE=after-dependencies

COSYVOICE_REPO="${COSYVOICE_REPO:-https://github.com/FunAudioLLM/CosyVoice}"
COSYVOICE_REF="${COSYVOICE_REF:-074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc}"
MATCHA_REPO="${MATCHA_REPO:-https://github.com/shivammehta25/Matcha-TTS}"
MATCHA_TTS_REF="${MATCHA_TTS_REF:-v0.0.7}"

runtime_prepare_sources() {
  installer_checkout_source "${COSYVOICE_REPO}" "${THIRD_PARTY_DIR}/CosyVoice" "${COSYVOICE_REF}" true true || return $?
  installer_checkout_source "${MATCHA_REPO}" "${THIRD_PARTY_DIR}/Matcha-TTS" "${MATCHA_TTS_REF}" false true || return $?
}

runtime_install_extra_deps() {
  if installer_is_image_mode; then
    installer_require_cpp_compiler c++ || return $?
  else
    local requirement
    requirement="$(installer_python "${RUNTIME_DEPS_HOOK_DIR}/check_onnxruntime.py" \
      "${RUNTIME_DIR}/pyproject.toml" ${RUNTIME_EXTRAS[@]+"${RUNTIME_EXTRAS[@]}"})" || return $?
    if [[ -n "${requirement}" ]]; then
      installer_pip install --force-reinstall --no-deps "${requirement}" || return $?
    fi
  fi
}
