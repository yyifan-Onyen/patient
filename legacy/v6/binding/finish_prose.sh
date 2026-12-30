#!/usr/bin/env bash
# Insert only the two failed reads after the current training process.
# The per-size queue waits, its active model runs uninterrupted.
source binding/job.sh 4
queue=$(cat "$OUT/replicate-4.pid")
child=$("$PY" -c "from binding.sample import OUT;import json;print(json.loads((OUT/'base-4-paired-37/launch.json').read_text())['pid'])")
echo $$ > "$OUT/finish-prose.pid"
function patient_queue_is_owned {
    [[ "$(readlink -f /proc/$queue/cwd)" == "$PWD" &&
       $(cat "$OUT/replicate-4.pid") == "$queue" &&
       "$(tr '\0' ' ' < "/proc/$queue/cmdline")" == 'bash binding/replicate.sh 4 ' &&
       "$(cut -d' ' -f22 < "/proc/$queue/stat")" == "$start" ]]
}
function resume_patient_queue {
    if patient_queue_is_owned;then
       kill -CONT "$queue"
       echo "$(date -u) resumed $queue"
    fi
}
start=$(cut -d' ' -f22 < "/proc/$queue/stat")
patient_queue_is_owned
[[ "$(cut -d' ' -f4 < "/proc/$child/stat")" == "$queue" ]]
[[ "$(readlink -f /proc/$child/cwd)" == "$PWD" ]]
[[ "$(tr '\0' ' ' < "/proc/$child/cmdline")" == "$PY -u -m binding.learn 4 paired 37 --mode base " ]]
echo "$(date -u) queue=$queue child=$child start=$start"
trap resume_patient_queue EXIT
trap 'exit 1' HUP TERM INT
kill -STOP "$queue"
while [[ -r /proc/$child/stat ]] && [[ "$(cut -d' ' -f3 < "/proc/$child/stat")" != Z ]];do sleep 2;done
[[ -s "$OUT/base-4-paired-37/done.json" ]]
for label in granite q14 materialize;do
    echo "$(date -u) $label"
    log="$OUT/prose-reread-$label.log"
    [[ ! -e "$log" ]]
    "$PY" -u -m binding.prose "$label" > "$log" 2>&1
done
echo "$(date -u) materialized"
