#!/usr/bin/env bash
# Redraw the teaser and the method figure: the curve from stored readings, then both TikZ sources.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
CUDA_VISIBLE_DEVICES="" "$OCD_PY" -m analysis.teaser_curve
cd docs/paper/figures/src
for name in teaser method; do
    tectonic -X compile -C --outdir .. "$name.tex"
done
