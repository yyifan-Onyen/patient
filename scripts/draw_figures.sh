#!/usr/bin/env bash
# Redraw the teaser and the method figure from their TikZ sources. analysis.figures writes the quotes and numbers they show.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
cd docs/paper/figures/src
for name in teaser method; do
    tectonic -X compile -C --outdir .. "$name.tex" &
done
wait
