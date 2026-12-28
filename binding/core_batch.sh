#!/usr/bin/env bash
source binding/job.sh "$1"
echo $$ > "$OUT/core-batch-$1-$$.pid"
exec "$PY" -u -m binding.core_batch "$@"
