#!/usr/bin/env bash
# Wait until a GPU has GIB free, so that a job never takes memory that others on the card need:
#   bash scripts/room.sh GPU GIB && bash scripts/patient.sh ...
set -euo pipefail
until (( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) >= $2 * 1024 )); do sleep 60; done
