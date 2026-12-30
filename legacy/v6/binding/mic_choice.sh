#!/usr/bin/env bash
# Post hoc diagnostic. The response block uses one whole GPU for vLLM.
b=$1 board=$2 mode=$3
case "$b-$board" in [48]-[4567]) ;; *) exit 2;; esac
case "$mode" in ranks|draws) ;; *) exit 2;; esac
source binding/job.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_V2_MODEL_RUNNER=0
echo "$(date -u) size $b $mode board $board PID $$"
exec "$PY" -u -m binding.mic_choice "$mode" --size "$b"
