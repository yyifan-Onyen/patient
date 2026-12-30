#!/usr/bin/env bash
# After the first paired/uniform factorial, evaluate in one engine per size.
source binding/job.sh "$1"
b=$1
echo $$ > "$OUT/stage2-$b.pid"
until grep -q 'UTC .* completed$' "$OUT/stage1-$b.log"; do
  [[ -e /proc/$(cat "$OUT/stage1-$b.pid") ]] || { echo "Previous sequence failed"; exit 1; }
  sleep 5
done
echo "$(date -u) starting first factorial evaluation"
export VLLM_USE_V2_MODEL_RUNNER=0
"$PY" -m binding.assessment "$b" > "$OUT/assess1-$b.log" 2>&1
unset VLLM_USE_V2_MODEL_RUNNER
for method in hard uncertain sft dpo; do
  echo "$(date -u) $b $method 27"
  if [[ $method == sft || $method == dpo ]]; then
    micro=8
    [[ "$b" = 4 ]] && micro=16
    "$PY" -m binding.learn "$b" "$method" 27 --micro "$micro" > "$OUT/learn-$b-base-$method-27.log" 2>&1
  else
    "$PY" -m binding.learn "$b" "$method" 27 > "$OUT/learn-$b-base-$method-27.log" 2>&1
  fi
done
echo "$(date -u) completed"
