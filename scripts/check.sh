#!/usr/bin/env bash
# Code checks of todo.txt §4: ruff format, ruff check and the unit tests (no GPU).
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
cd "$OCD_REPO"
"$OCD_RUNTIME_ENV/bin/ruff" format --check ocd_bench patientrsi analysis tests
"$OCD_RUNTIME_ENV/bin/ruff" check ocd_bench patientrsi analysis tests
"$OCD_PY" -m pytest
