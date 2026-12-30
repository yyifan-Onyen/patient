#!/usr/bin/env bash
# Run only after preregistration. Device placement and hashes are validated again by the Python driver.
source binding/job.sh "$1"
b=$1
board=$2
shift 2
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0
[[ -f "$OUT/registry/plan.json" ]]
echo $$ > "$OUT/held-$b-$board.pid"
for section in "$@";do
    [[ "$section" == core || "$section" == augment || "$section" == transfer || "$section" == form || "$section" == ppo || "$section" == direction ]]
    family=$section
    if [[ "$section" == transfer ]];then family=core;fi
    "$PY" -u -m binding.freeze activate "$b" "$family"
done
"$PY" -u -m binding.freeze run "$b" "$@"
echo "$(date -u) complete"
