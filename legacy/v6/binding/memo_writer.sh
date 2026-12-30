#!/usr/bin/env bash
# One independent writer on a single fully available device.
source binding/job.sh 4
board=$1
shift
case "$board" in
    [4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
    *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) writer card $board pid $$ parts $*"
exec "$PY" -u -m binding.memo_writer produce "$@"
