#!/usr/bin/env bash
# Generate, read and summarize policies of one run folder on one GPU.
# usage: cross_eval.sh CONFIG GPU SPLIT NAME...
set -euo pipefail
cd "$(dirname "$0")/.."
export PATIENT_CONFIG="$1"
gpu="$2" split="$3"
shift 3
run=$(sed -n 's/^run: *//p' "configs/$PATIENT_CONFIG")
bash scripts/acl.sh "$gpu" generate "$@" --split "$split" --parts core --fraction 0.60
bash scripts/acl.sh "$gpu" score "$@" --split "$split" --parts core --reader J14 --fraction 0.60
bash scripts/acl.sh "$gpu" traits "${@/#/$run/}" --split "$split" --fraction 0.60
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6" "$OCD_PY" -m analysis.cross --split "$split" --review "$@"
echo "$(date -Is) FINISHED $PATIENT_CONFIG $split $*"
