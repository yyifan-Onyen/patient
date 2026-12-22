#!/usr/bin/env bash
# Start only after the training queue has released the allowed cards.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=5,6,7 OCD_GPUS=5,6,7 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:$PATH"
for entry in "$OCD_PY" "$CUDA_HOME" "$LD_PRELOAD" "$CUDA_HOME/bin/nvcc"; do
    resolved="$(readlink -f "$entry")"
    [[ "$resolved" == "$OCD_RUNTIME_ENV" || "$resolved" == "$OCD_RUNTIME_ENV/"* ]] || exit 1
    echo "$resolved"
done
runs="$OCD_RAID/runs/ocd_rsi"
queue="$runs/variants-20261214-567"
exec 8>"$queue/transfer.lock"
flock -n 8 || exit 1
echo "$$" > "$queue/transfer.pid"
exec 9>"$queue/queue.lock"
flock 9
cfg=configs/dev_v5_variants_567.yaml
root="$runs/dev-v5-variants-20261214-567"
"$OCD_PY" - "$cfg" <<'PY'
from pathlib import Path
import sys
from analysis.grpo_variants import VARIANTS, summarize
from ocd_bench import config, store
c=config.load(sys.argv[1])
data = summarize()
assert c["gpus"] == [5,6,7] and c["split"] == "dev" and c["bench"]["version"] == "v5"
assert c["seed"] == 20261207 and c["k"] == 8
assert all(p["gpu"] in c["gpus"] for placements in [*c["workers"].values(),c["fidelity_boost"]["extra"]] for p in placements)
for name in VARIANTS:
    result=store.read_json(Path(c["paths"]["runs"])/data["arms"][name]["run"]/"grpo.json")
    assert c["arms"][name] == {"model": result["model"], "prompt": "standard"}
    assert (Path(result["model"])/"config.json").is_file()
folder = Path(c["paths"]["runs"])/c["run"]
store.cached(folder/"design.json", [c["_hash"], data], lambda: list(VARIANTS))
PY
for arm in no_veto no_null absolute seed2 seed3; do
    if [[ -s "$root/$arm/arm.json" && -s "$root/$arm/summary.json" ]]; then continue; fi
    until nvidia-smi -i 5,6,7 --query-gpu=memory.free --format=csv,noheader,nounits |
          awk 'BEGIN {ok=1} $1<77000 {ok=0} END {exit !(ok && NR==3)}'; do
        echo "$(date -Is) waiting for room on 5,6,7"
        sleep 30
    done
    echo "$(date -Is) starting v5 $arm"
    "$OCD_PY" -m ocd_bench evaluate "$cfg" --arm "$arm" > "$queue/v5-$arm-$(date +%s).log" 2>&1
    test -s "$root/$arm/arm.json"
    echo "$(date -Is) finished v5 $arm"
done
"$OCD_PY" -m analysis.grpo_v5
