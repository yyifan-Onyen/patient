#!/usr/bin/env bash
# Run the dev evaluation first and then the prespecified non-interactive baselines.
source binding/job.sh "$1"
b=$1
echo $$ > "$OUT/second-$b.pid"
until grep -q 'UTC .* completed$' "$OUT/stage1-$b.log"; do
  [[ -e /proc/$(cat "$OUT/stage1-$b.pid") ]] || { echo "Stage 1 ended early"; exit 1; }
  sleep 4
done
date -u
VLLM_USE_V2_MODEL_RUNNER=0 "$PY" -m binding.assessment "$b" > "$OUT/assess1-$b.log" 2>&1
for method in hard uncertain exact sft dpo; do
  echo "$(date -u) $b $method 27"
  if [[ $method == hard || $method == uncertain ]]; then
    "$PY" -m binding.learn "$b" "$method" 27 > "$OUT/learn-$b-base-$method-27.log" 2>&1
  else
    "$PY" -m binding.augment "$b" "$method" 27 > "$OUT/learn-$b-base-$method-27.log" 2>&1
  fi
done
echo "$(date -u) completed"
