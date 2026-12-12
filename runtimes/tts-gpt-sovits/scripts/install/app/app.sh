#!/usr/bin/env bash

runtime_manifest_extra_json() {
  if installer_is_image_mode; then
    installer_python - "${THIRD_PARTY_DIR}" <<'PY'
import json, sys
print(json.dumps({"thirdParty": sys.argv[1]}))
PY
  else
    installer_python - "${THIRD_PARTY_DIR}" "${DOMAIN_MODELS_DIR}/pretrained" <<'PY'
import json, sys
print(json.dumps({"thirdParty": sys.argv[1], "pretrainedDir": sys.argv[2]}))
PY
  fi
}

runtime_print_summary_extra() {
  echo "  third-party: ${THIRD_PARTY_DIR}"
  echo "  pretrained:  ${DOMAIN_MODELS_DIR}/pretrained"
}
