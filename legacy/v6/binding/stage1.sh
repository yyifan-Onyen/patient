#!/usr/bin/env bash
source binding/job.sh "$1"
b=$1
g=$CUDA_VISIBLE_DEVICES
echo $$ > "$OUT/stage1-$b.pid"
until [[ -f "$OUT/train-$b-base-147.jsonl" && -f "$OUT/dev-$b-explain-900.jsonl" ]]; do sleep 3; done
if [[ -S "$TMPDIR/bind27-${b}b.sock" ]]; then
    "$PY" - "$b" "$g" <<'PY'
import sys
from binding.sample import *
b,g=map(int,sys.argv[1:])
info=rpc(b,{'op':'info'})
assert info['pid']==int((OUT/f'start{g}.pid').read_text()) and info['gpu']==str(g) and info['model']==model(b)
print(info,rpc(b,{'op':'end'}))
PY
    while [[ -e /proc/$(cat "$OUT/start$g.pid") ]]; do sleep 1; done
fi
function bind_stage_one {
    local label="$1"
    shift
    echo "$(date -u) $b $label $*"
    "$PY" -m binding.learn "$b" "$@" > "$OUT/learn-$b-$label.log" 2>&1
}
bind_stage_one smoke paired 27 --steps 3 --tag smoke
for mode in base recall; do
    for method in paired shuffle vanilla uniform; do
        bind_stage_one "$mode-$method-27" "$method" 27 --mode "$mode"
    done
done
echo "$(date -u) completed"
