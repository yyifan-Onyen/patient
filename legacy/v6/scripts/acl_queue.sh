#!/usr/bin/env bash
# Arguments GPU then method:seed[:micro] jobs. Completed jobs are idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
export CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
for target in "$OCD_PY" "$CUDA_HOME" "$LD_PRELOAD"; do
    case "$(readlink -f "$target")/" in "$OCD_RUNTIME_ENV"/*) ;; *) exit 2 ;; esac
done
root=$(CUDA_VISIBLE_DEVICES="" "$OCD_PY" -c 'from patientrsi.protocol import ROOT; print(ROOT)')
mkdir -p "$root"
gpu=$1
shift
case "$gpu" in 4|5|6|7) ;; *) exit 2 ;; esac
for job in "$@"; do
    IFS=: read -r method seed batch <<< "$job"
    options=()
    if [[ -n "$batch" ]]; then options=(--micro "$batch"); fi
    name="$method-$seed"
    if [[ -f "$root/$name/done.json" ]]; then continue; fi
    # Leave room for other jobs and for the longest prompts observed in a run.
    # Only choose a smaller microbatch before a new job has a training manifest.
    while true; do
        available=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( available >= 70000 )); then break; fi
        if [[ ! -e "$root/$name/spec.json" && -z "$batch" ]] && (( available >= 55000 )); then
            if [[ "$method" == sft ]]; then options=(--micro 4); else options=(--micro 2); fi
            echo "$(date -Is) sharing GPU $gpu with ${options[*]}"
            break
        fi
        sleep 20
    done
    echo "$(date -Is) starting $name on $gpu"
    if [[ "$seed" == pilot ]]; then
        bash scripts/acl.sh "$gpu" train "$method" --smoke "${options[@]}" >"$root/$name.log" 2>&1
    else
        bash scripts/acl.sh "$gpu" train "$method" --seed "$seed" "${options[@]}" >"$root/$name.log" 2>&1
    fi
    echo "$(date -Is) completed $name"
done
