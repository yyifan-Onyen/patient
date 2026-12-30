#!/usr/bin/env bash
# One stage of the main study on one GPU:  bash scripts/patient.sh <4b|8b> <GPU|cpu> <stage> [options]
{  # read the whole file first, so that an edit does not disturb a running job
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ "${3:-} ${4:-}" == "train dpo" ]] && export OCD_ENV=patient-rsi  # verl has no DPO trainer, TRL has
source scripts/env.sh
export PATIENT_CONFIG="reaction${1%b}.yaml"
[[ -f "configs/$PATIENT_CONFIG" ]] || { echo "Unknown size $1" >&2; exit 2; }
case ",$OCD_GPUS,cpu," in *",$2,"*) ;; *) echo "GPU $2 is not allowed" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="${2/cpu/}"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin" CUDA_HOME="$OCD_RUNTIME_ENV"
export LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6" PYTORCH_ALLOC_CONF=expandable_segments:True
export MASTER_PORT="$((20000 + $$ % 20000))"  # trainers on one host must not share a rendezvous port
for file in "$OCD_PY" "$LD_PRELOAD" "$CUDA_HOME"; do
    [[ "$(readlink -f "$file")/" == "$OCD_RUNTIME_ENV"/* ]] || { echo "$file is outside the environment" >&2; exit 2; }
done
shift 2
# Ray and verl keep sockets under /tmp. Every run sees a folder of its own there, which is removed when it succeeds.
private="$(mktemp -d "$OCD_RAID/tmp/run-XXXXXX")"
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
unshare --user --map-current-user --keep-caps --mount \
    bash -c 'mount --bind "$0" /tmp && exec "$@"' "$private" "$OCD_PY" -m "${MODULE:-patientrsi}" "$@"
rm -rf "$private"
exit
}
