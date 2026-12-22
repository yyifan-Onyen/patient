#!/usr/bin/env bash
# Single entry point; environment options are parsed by label.py.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${PYTHON:-python3}" -u "$SCRIPT_DIR/label.py" "$@"
