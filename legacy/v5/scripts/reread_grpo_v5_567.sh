#!/usr/bin/env bash
# Follow the main development evaluation. The second reader reuses every patient response.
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
queue="$OCD_RAID/runs/ocd_rsi/variants-20261214-567"
exec 7>"$queue/reread.lock"
flock -n 7 || exit 1
echo "$$" > "$queue/reread.pid"
cfg=configs/reread_v5_variants_567.yaml
echo "$(date -Is) waiting for primary results"
sha256sum "$cfg"
exec 8>"$queue/transfer.lock"
flock 8
exec 9>"$queue/queue.lock"
flock 9
"$OCD_PY" - "$cfg" <<'PY'
from pathlib import Path
import sys
from analysis.grpo_variants import VARIANTS
from ocd_bench import config, sampling, store
c = config.load(sys.argv[1])
primary = config.load("configs/dev_v5_variants_567.yaml")
source = Path(primary["paths"]["runs"]) / primary["run"]
study = store.read_json(source / "comparison.json")
assert not study["pending"] and tuple(c["arms"]) == VARIANTS
assert c["gpus"] == [5, 6, 7] and c["split"] == "dev" and c["bench"]["version"] == "v5"
assert all(p["gpu"] in c["gpus"] for places in c["workers"].values() for p in places)
assert sampling.reading_plan(c) == sampling.reading_plan(config.load("configs/reread_jtest_v5.yaml"))
for name, arm in c["arms"].items():
    assert arm == {"replies": str(source / name), "fidelity": False}
    assert store.file_digest(source / name / "records.jsonl") == study["records_sha256"][name]
keys = [c["_hash"], study["records_sha256"]]
store.cached(Path(c["paths"]["runs"]) / c["run"] / "design.json", keys, lambda: list(VARIANTS))
PY
until nvidia-smi -i 5,6,7 --query-gpu=memory.free --format=csv,noheader,nounits |
      awk 'BEGIN {ok=1} $1<77000 {ok=0} END {exit !(ok && NR==3)}'; do
    echo "$(date -Is) waiting for room on 5,6,7"
    sleep 30
done
echo "$(date -Is) starting second reader"
"$OCD_PY" -m ocd_bench evaluate "$cfg"
echo "$(date -Is) finished second reader"
