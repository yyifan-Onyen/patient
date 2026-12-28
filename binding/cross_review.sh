#!/usr/bin/env bash
# One frozen reader, main panel followed by the crossed selection experiment.
source binding/job.sh 4
name=$1
board=$2
case "$name-$board" in
  olmo-[4567]|mistral-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo $$ > "$OUT/cross-review-$name-$board.pid"
echo "$(date -u) $name gpu $board"
exec "$PY" -u -m binding.cross_screen review --name "$name"
