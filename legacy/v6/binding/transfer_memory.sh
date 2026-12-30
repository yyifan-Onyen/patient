#!/usr/bin/env bash
source binding/job.sh "$1"
b=$1;board=$2;phase=$3;shift 3
case "$b-$board" in
    [48]-[45]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
    *) exit 2 ;;
esac
case "$phase" in
    check|run) ;;
    *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
if [[ "$b" == 4 ]];then threshold=35800;else threshold=40700;fi
free=$(nvidia-smi -i "$board" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "$(date -u) $b $board $phase $* $free MiB available"
[[ "$free" -ge "$threshold" ]]
"$PY" -u -m binding.transfer_memory "$phase" "$b" "$@"
echo "$(date -u) finished $b $board $phase $*"
