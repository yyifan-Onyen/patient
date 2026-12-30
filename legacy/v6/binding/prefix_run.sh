#!/usr/bin/env bash
# Only new public inputs and reviewer prompts for the statement supplement.
set -euo pipefail
case "$1" in
  4|8) size=$1 ;;
  olmo|granite) size=4 ;;
  *) exit 2 ;;
esac
source binding/job.sh "$size"
case "$2" in
  [4567]) export CUDA_VISIBLE_DEVICES="$2" OCD_GPUS="$2" ;;
  *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) supplementary statements $1 board $2 pid $$"
case "$1" in
  4|8) exec "$PY" -u -m binding.prefix_read run --size "$1" ;;
  olmo|granite) exec "$PY" -u -m binding.prefix_review run --judge "$1" ;;
esac
