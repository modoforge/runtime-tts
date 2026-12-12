#!/usr/bin/env bash

runtime_manifest_extra_json() {
  installer_python - "${THIRD_PARTY_DIR}" <<'PY'
import json, sys
print(json.dumps({"thirdParty": sys.argv[1]}))
PY
}

runtime_print_summary_extra() {
  echo "  third-party: ${THIRD_PARTY_DIR}"
}
