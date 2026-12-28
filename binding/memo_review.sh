#!/usr/bin/env bash
# Use an exclusive device. The writer and both readers have independent checkpoints.
source binding/job.sh 4
which=$1
board=$2
shift 2
case "$which" in olmo|granite) ;; *) exit 2 ;; esac
case "$board" in [4567]) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0 TOKENIZERS_PARALLELISM=false
echo "$(date -u) reviewer $which board $board pid $$ $*"
exec "$PY" -u -m binding.memo_review run --reviewer "$which" "$@"
