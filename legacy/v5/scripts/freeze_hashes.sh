#!/usr/bin/env bash
# Step 6 (todo §五 6): sha256 of the frozen bench (cards, items, manifests of bench v6 = the final 700-patient bench,
# and of the earlier v3 and v4 used by the 12-07 runs; the training banks' admission results of v3 and v6), of every config and every code, script and test file of the study, and of GOAL.md; one
# "<sha256>  <path>" line each, then one digest over the list. Usage: bash scripts/freeze_hashes.sh > <file>
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
cd "$OCD_REPO"
data="$OCD_RAID/data/ocd_rsi"
admission="$(sed -n 's/^  admission: *\${paths.runs}\/\([^ ]*\).*/\1/p' configs/base.yaml)"
admission_v6="$(sed -n 's/^  admission: *\${paths.runs}\/\([^ ]*\).*/\1/p' configs/bench_v6.yaml)"
list="$(
  sha256sum "$data"/bench-v6/*.json* "$OCD_RAID/runs/ocd_rsi/$admission_v6"
  sha256sum "$data"/bench-v3/*.json* "$data"/bench-v4/*.json* "$OCD_RAID/runs/ocd_rsi/$admission"
  find configs ocd_bench patientrsi analysis scripts tests -type f -not -path "*/__pycache__/*" \
    \( -name "*.py" -o -name "*.yaml" -o -name "*.sh" -o -name "*.json" -o -name "*.md" \) | sort | xargs sha256sum
  sha256sum pyproject.toml .agent/GOAL.md
)"
echo "$list"
echo "all: $(echo "$list" | sha256sum | cut -c1-64)"
