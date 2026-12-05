#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 0 && "$1" != -* ]]; then
  config="$1"
  shift
  set -- --config "$config" "$@"
fi
exec "${CODANCE_PYTHON:-python}" -m codance.cli infer "$@"
