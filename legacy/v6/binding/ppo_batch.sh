#!/usr/bin/env bash
# Standalone formal trial. Card 4 or 5 may only be used in an available slot.
source binding/job.sh "$1"
case "$1-$3" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$3" OCD_GPUS="$3" ;;
  *) exit 2 ;;
esac
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=27 HF_HUB_OFFLINE=1
[[ -e "$OUT/ppo-check/d-4.json" && -e "$OUT/ppo-check/d-8.json" ]]
trial=$2
case "$trial" in 27|37|47) ;; *) exit 2;; esac
if [[ "$1" = 4 ]];then micro=16;forward=64;else micro=8;forward=64;fi
exec "$PY" -u -m binding.ppo_replay "$1" formal "$trial" --tag d --micro "$micro" --forward "$forward"
