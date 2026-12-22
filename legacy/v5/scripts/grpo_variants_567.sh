#!/usr/bin/env bash
# Execute one development study at a time. No test-set inference.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/env.sh
export OCD_GPUS=5,6,7 CUDA_VISIBLE_DEVICES=5,6,7 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:$PATH"
for entry in "$OCD_PY" "$CUDA_HOME" "$LD_PRELOAD" "$CUDA_HOME/bin/nvcc"; do
    file="$(readlink -f "$entry")"
    [[ "$file" == "$OCD_RUNTIME_ENV" || "$file" == "$OCD_RUNTIME_ENV/"* ]] || exit 1
    printf '%s\n' "$file"
done
runs="$OCD_RAID/runs/ocd_rsi"
batch="$runs/variants-20261214-567"
mkdir -p "$batch"
exec 9>"$batch/queue.lock"
flock -n 9 || { echo 'Variant queue already running' >&2; exit 1; }
echo "$$" > "$batch/queue.pid"
if [[ $# == 0 ]]; then
    set -- no_veto no_null absolute seed2 seed3
fi
for name in "$@"; do
    case "$name" in
        no_veto|no_null|absolute|seed2|seed3) ;;
        *) echo "Unknown variant $name" >&2; exit 1 ;;
    esac
    cfg="configs/grpo_${name}_567.yaml"
    run="grpo-$name-20261214-567"
    if [[ -f "$runs/$run/grpo.json" ]]; then
        echo "$run already evaluated"
        continue
    fi
    "$OCD_PY" - "$cfg" "$run" <<'PY'
import sys
from pathlib import Path
from ocd_bench.config import load
from patientrsi.baselines.grpo import plan
c = load(sys.argv[1])
assert c["run"] == sys.argv[2] and c["bench"]["version"] == "v3"
assert c["gpus"] == [5,6,7] and c["grpo"]["gpu"] == 5
assert c["seed"] == 20261207 and c["grpo"]["learning_rate"] == 1e-4
assert all(p["gpu"] in c["gpus"] for placements in [*c["workers"].values(),c["fidelity_boost"]["extra"]] for p in placements)
for k in ("runs","checkpoints"):
    folder = Path(c["paths"][k]) / c["run"]
    if folder.exists() and not (folder/"schedule.json").exists():
        raise RuntimeError(f"Unrecognized run directory {folder}")
schedule=plan(c)
assert schedule["replies"] == 32000 and schedule["generations"] == 50
PY
    until nvidia-smi -i 5,6,7 --query-gpu=memory.free --format=csv,noheader,nounits |
          awk 'BEGIN {ok=1} $1<77000 {ok=0} END {exit !(ok && NR==3)}'; do
        echo "$(date -Is) waiting for room on 5,6,7"
        sleep 30
    done
    stamp="$(date +%s)"
    echo "$(date -Is) starting $run"
    "$OCD_PY" -m patientrsi grpo "$cfg" > "$batch/$name-$stamp.log" 2>&1 &
    child=$!
    echo "$child" > "$batch/$name.pid"
    wait "$child"
    test -s "$runs/$run/grpo.json"
    echo "$(date -Is) finished $run"
done
