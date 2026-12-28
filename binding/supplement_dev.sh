#!/usr/bin/env bash
# Fill any missing dev traces from the dual-board supplementary fits.
# Use the original development reader, adapters and single-size layout.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in 4-6|8-7) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" VLLM_USE_V2_MODEL_RUNNER=0
echo "$(date -u) size $b dev on $board pid $$"
"$PY" - <<'PY'
import os
from binding.grid import ready
b = 4 if os.environ["CUDA_VISIBLE_DEVICES"] == "6" else 8
assert len(list(ready(b,"supplementary"))) == 57
PY
exec "$PY" -u -m binding.grid "$b" --phase supplementary

