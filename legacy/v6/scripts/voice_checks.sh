#!/usr/bin/env bash
# Everything about the voice of finished policies that needs no GPU: classifier, first eight words, openings and the
# words after them, on stored replies. usage: voice_checks.sh CONFIG RUN BASE SPLIT NAME...
set -euo pipefail
cd "$(dirname "$0")/.."
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
export PATIENT_CONFIG="$1" CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6" OMP_NUM_THREADS=8
run="$2" base="$3" split="$4"
shift 4
for name in "$@"; do
    "$OCD_PY" -m analysis.classifier "$run/$name" --split "$split" &
    "$OCD_PY" -m analysis.classifier "$run/$name" --split "$split" --words 8 &
    "$OCD_PY" -m analysis.openings "$base" "$run/$name" --split "$split" &
    "$OCD_PY" -m analysis.after_opening "$base" "$run/$name" --split "$split" &
    for job in $(jobs -p); do wait "$job"; done
done
