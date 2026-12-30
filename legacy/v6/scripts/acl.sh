#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6" CUDA_HOME="$OCD_RUNTIME_ENV"
for file in "$OCD_PY" "$LD_PRELOAD" "$CUDA_HOME"; do
    case "$(readlink -f "$file")/" in "$OCD_RUNTIME_ENV"/*) ;; *) exit 2 ;; esac
done
case "$1" in 4|5|6|7) export CUDA_VISIBLE_DEVICES="$1" ;; cpu) export CUDA_VISIBLE_DEVICES="" ;; *) exit 2 ;; esac
export MASTER_PORT="$((29500 + ${1/cpu/0}))"  # two trainers on this host must not share a rendezvous port
shift
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec "$OCD_PY" -m patientrsi "$@"
