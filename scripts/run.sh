#!/usr/bin/env bash
# One stage, one command:  bash scripts/run.sh <ocd_bench|patientrsi> <stage> <config.yaml> [options]
# e.g. bash scripts/run.sh ocd_bench evaluate configs/core_dev.yaml
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
cd "$OCD_REPO"
package="$1"; shift
exec "$OCD_PY" -m "$package" "$@"
