#!/usr/bin/env bash
# From the patient repo: bash docs/paper/binding/build.sh
set -eu
umask 077
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="" PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6" CUDA_HOME="$OCD_RUNTIME_ENV"
export R="$OCD_RAID" OUT="$OCD_RAID/runs/bind27"
target="$OUT/typeset"
mkdir -p "$target"
cd docs/paper/binding
tectonic -X compile --only-cached --keep-logs --outdir "$target" paper.tex
cp "$target/paper.pdf" Verification.pdf
pdfinfo Verification.pdf | grep -E 'Pages|Page size'
