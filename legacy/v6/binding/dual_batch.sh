#!/usr/bin/env bash
# 4 means the waiting supplement-4 driver on GPU 6, for 8B transfer only.
# 8 means the waiting supplement-8 driver on GPU 7, for the 8B core only.
source binding/job.sh "$1"
export VLLM_USE_V2_MODEL_RUNNER=0
echo $$ > "$OUT/dual-batch-$1-$$.pid"
exec "$PY" -u -m binding.dual_batch "$@"
