#!/usr/bin/env bash
# A CPU-only module of the main study:  bash scripts/run.sh analysis.results --judge oss_20b
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
cd "$OCD_REPO"
export CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
exec "$OCD_PY" -m "$@"
