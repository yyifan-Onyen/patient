#!/usr/bin/env bash
# Use only the exact policies listed in the independent test lock.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
export CUDA_VISIBLE_DEVICES="" CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
for target in "$OCD_PY" "$CUDA_HOME" "$LD_PRELOAD"; do
    case "$(readlink -f "$target")/" in "$OCD_RUNTIME_ENV"/*) ;; *) exit 2 ;; esac
done
phase=${1:-all}
case "$phase" in ready|generate|score|all) ;; *) exit 2 ;; esac
manifest=$("$OCD_PY" - "$phase" <<'PY'
import sys
from patientrsi.evaluate import REFERENCES, check_policy, freeze
from patientrsi.protocol import ROOT
from ocd_bench.store import read_json
choice=read_json(ROOT / "freeze.json")["result"]["selection"]["method"]
lock=freeze(choice)
assert len(lock["models"]) == 16
print(choice)
for name in lock["models"]:
    if name not in REFERENCES and not (ROOT/name/"done.json").exists():
        if sys.argv[1]=="ready":
            continue
        raise RuntimeError("Pending replication: "+name)
    check_policy("test",name)
    print(name)
PY
)
mapfile -t policies <<< "$manifest"
method=${policies[0]}
names=("${policies[@]:1}")
echo "$(date -Is) $method $phase ${names[*]}"
if [[ "$phase" != score ]]; then
    "$OCD_PY" -m analysis.acl_wave "${names[@]}" --split test --reader off
    if [[ ${#names[@]} == 16 ]]; then
        "$OCD_PY" -m analysis.acl_human --method "$method"
    fi
fi
if [[ "$phase" == score || "$phase" == all ]]; then
    "$OCD_PY" -m analysis.acl_wave "${names[@]}" --split test --stop
fi
echo "$(date -Is) FINISHED"
