#!/usr/bin/env bash
# Finite queue of independent repetitions. A failed arm cannot silently
# count as complete or block other prespecified runs.
source binding/job.sh "$1"
b=$1
echo $$ > "$OUT/replicate-$b.pid"
previous=$(cat "$OUT/second-$b.pid")
while [[ -e /proc/$previous ]]; do sleep 8; done
if ! grep -q 'UTC .* completed$' "$OUT/second-$b.log"; then
    echo "$(date -u) PREVIOUS PHASE INCOMPLETE"
fi
function run_patient_replication {
    local tag=$1
    shift
    local file="$OUT/repl-$b-$tag.log"
    echo "$(date -u) $b $tag $*"
    if [[ -e "$file" ]]; then
        file="$OUT/repl-$b-$tag-$(date -u +%s).log"
    fi
    if ! "$PY" -u -m "$@" > "$file" 2>&1; then
        echo "$(date -u) NEEDS REVIEW $file"
    fi
}
if [[ "$b" = 4 ]]; then
    for task in oss granite q14 materialize; do
        run_patient_replication "prose-$task" binding.prose "$task"
    done
fi
for t in 37 47; do
    for mode in base recall; do
        for method in paired shuffle vanilla uniform; do
            run_patient_replication "$mode-$method-$t" binding.learn "$b" "$method" "$t" --mode "$mode"
        done
    done
done
for t in 37 47; do
    for arm in hard uncertain; do
        run_patient_replication "base-$arm-$t" binding.learn "$b" "$arm" "$t"
    done
    for arm in exact sft dpo; do
        run_patient_replication "base-$arm-$t" binding.augment "$b" "$arm" "$t"
    done
done
echo "$(date -u) completed"
