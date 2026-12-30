#!/usr/bin/env bash
set -euo pipefail
source binding/job.sh "$1"
case "$1-$5" in
  4-4|4-6|8-5|8-7) export CUDA_VISIBLE_DEVICES="$5" OCD_GPUS="$5" ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1
echo $$ > "$OUT/ppo-check-$1-$2.pid"
for step in full resume compare;do
   "$PY" -u -m binding.ppo_response "$1" "$step" --tag "$2" --micro "$3" --forward "$4"
done
