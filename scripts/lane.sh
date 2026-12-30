#!/usr/bin/env bash
# Work through a shared queue on one GPU:  bash scripts/lane.sh GPU QUEUE
# QUEUE holds one command per line, with {gpu} for the GPU. Lines can be appended while lanes run. Each lane takes the
# first line that is left. A failed command is logged to QUEUE.log and does not stop the lane. The line "stop" ends one.
set -uo pipefail
gpu="$1" queue="$2" logs="$2.d"
cd "$(dirname "$0")/.."
mkdir -p "$logs"
take() {
    (
        flock 9
        line="$(head -n 1 "$queue")"
        [[ -n "$line" ]] && sed -i 1d "$queue"
        printf '%s' "$line"
    ) 9> "$queue.lock"
}
note() { echo "$(date '+%m-%d %H:%M:%S') gpu$gpu $*" >> "$queue.log"; }
while true; do
    job="$(take)"
    [[ "$job" == stop ]] && break
    [[ -z "$job" ]] && { sleep 10; continue; }
    job="${job//\{gpu\}/$gpu}"
    file="$logs/$(date +%m%d-%H%M%S)-gpu$gpu-$(tr -cs 'a-zA-Z0-9_' '-' <<< "$job" | cut -c1-80).log"
    note "START $job"
    if bash -c "$job" > "$file" 2>&1 < /dev/null; then note "DONE $job"; else note "FAILED($?) $job, see $file"; fi
done
note "LANE ENDED"
