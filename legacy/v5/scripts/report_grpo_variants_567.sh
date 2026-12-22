#!/usr/bin/env bash
# Follow one finite queue from grpo_variants_567.sh, or publish a completed comparison directly.
# The report worker never launches inference or training.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="" OCD_GPUS=5,6,7
runs="$OCD_RAID/runs/ocd_rsi"
queue="$runs/variants-20261214-567"
dest="$runs/paper-20261214-567"
mkdir -p "$queue" "$dest"
exec 8>"$queue/report.lock"
flock -n 8 || { echo "Report worker is running" >&2; exit 1; }
echo "$$" > "$queue/report.pid"
mode=once
if [[ $# == 1 && $1 == --follow ]]; then mode=follow; elif [[ $# != 0 ]]; then exit 2; fi
report=2026-12-14_grpo_variants.md
previous=-1
while true; do
    count=0
    for name in no_veto no_null absolute seed2 seed3; do
        if [[ -s "$runs/grpo-$name-20261214-567/grpo.json" ]]; then count=$((count+1)); fi
    done
    if [[ "$count" != "$previous" ]]; then
        echo "$(date -Is) checking $count/5 completed runs"
        stage="$(mktemp -d "$dest/variants-$count.XXXXXXXX")"
        if [[ "$count" == 5 ]]; then
            "$OCD_PY" -m analysis.variant_table "$stage"
        else
            "$OCD_PY" -m analysis.variant_table "$stage" --partial
        fi
        cp "$stage/$report" "docs/experiment/.$report.$$"
        mv "docs/experiment/.$report.$$" "docs/experiment/$report"
        cp "$stage/grpo_variants.json" "$dest/progress-$$.json"
        mv "$dest/progress-$$.json" "$dest/grpo_variants.json"
        previous="$count"
        echo "$(date -Is) results at $stage"
    fi
    if [[ $count == 5 ]]; then break; fi
    if [[ "$mode" != follow ]] || flock -n "$queue/queue.lock" true; then
        echo "Incomplete results. No changes to the manuscript." >&2
        exit 1
    fi
    sleep 45
done
bash scripts/check.sh
test -s "$stage/grpo_variants.tex"
paper="$OCD_REPO/docs/paper"
build="$(mktemp -d "$OCD_RAID/tmp/variants-paper.XXXXXXXX")"
echo "$(date -Is) preparing paper under $build"
unzip -q "$paper/PatientRSI-source.zip" -d "$build"
# Keep any intervening source changes, including new analysis sections, in the working copy.
verify_sources() {
    "$OCD_PY" - "$paper" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

paper = Path(sys.argv[1])
with ZipFile(paper / "PatientRSI-source.zip") as archive:
    for name in archive.namelist():
        if (paper / name).read_bytes() != archive.read(name):
            raise ValueError(f"{name} has been edited since packaging. Rebuild the paper before publishing results.")
PY
}
verify_sources
sha256sum "$paper"/PatientRSI{.pdf,-source.zip} > "$stage/before.sha256"
cp "$stage/grpo_variants.tex" "$build/tables/"
bash scripts/package_paper.sh "$build" | tee "$stage/build.log"
verify_sources
sha256sum --quiet --check "$stage/before.sha256"
if [[ -f "$paper/tables/grpo_variants.tex" ]]; then
    cmp "$paper/tables/grpo_variants.tex" "$stage/grpo_variants.tex"
fi
cp "$paper"/PatientRSI{.pdf,-source.zip} "$stage/"
for file in tables/grpo_variants.tex PatientRSI.pdf PatientRSI-source.zip; do
    cp "$build/$file" "$paper/$file.$$.tmp"
    mv "$paper/$file.$$.tmp" "$paper/$file"
done
sha256sum "$paper"/PatientRSI{.pdf,-source.zip} "$paper/tables/grpo_variants.tex" \
    "docs/experiment/$report" "$stage/grpo_variants.json" > "$stage/verified.sha256"
sha256sum --quiet --check "$stage/verified.sha256"
echo "$(date -Is) completed $stage"
