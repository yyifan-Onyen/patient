#!/usr/bin/env bash
# Finite two-field fits or one complete evaluation at one size.
set -euo pipefail
b=$1
board=$2
job=$3
shift 3
case "$b-$board" in [48]-[4567]) ;; *) exit 2;;esac
source binding/job.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" VLLM_USE_V2_MODEL_RUNNER=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) $b on $board $job $* shell $$"
case "$job" in
train)
    if [[ $# == 0 ]];then set -- 27 37 47;fi
    for t in "$@";do
        case "$t" in 27|37|47) ;; *) exit 2;;esac
        for arm in fact verdict; do
            f="$OUT/fields-$b-$arm-$t-$$-$(date -u +%s).log"
            echo "$(date -u) fitting $f"
            if ! "$PY" -u -m binding.field_train "$b" "$arm" "$t" > "$f" 2>&1; then
                tail -c850 "$f"
                exit 1
            fi
        done
    done
    ;;
dev|test)
    [[ $# == 0 ]]
    "$PY" -u -m binding.field_eval "$job" "$b"
    ;;
*) exit 2 ;;
esac
echo "$(date -u) complete"
