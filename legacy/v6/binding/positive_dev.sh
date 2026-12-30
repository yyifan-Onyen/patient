#!/usr/bin/env bash
# A finite tranche alongside an independent, low-memory SFT run.
source binding/job.sh "$1"
b=$1
card=$2
prior=$3
t=$4
shift 4
[[ "$card" == '4' || "$card" == '5' ]]
[[ "$prior" =~ ^[0-9]+$ ]]
while [[ -e /proc/$prior ]];do sleep 3;done
for arm in "$@";do
    free=$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits |tr -d '[:space:]')
    [[ "$free" =~ ^[0-9]+$ && "$free" -ge 48000 ]] || { echo "$(date -u) withheld $arm $free";exit 2; }
    target="$OUT/tr-positive-$b-$arm-$t-$(date -u +%s).log"
    echo "$(date -u) $b $card $arm $t $target"
    bash binding/propagate_one.sh "$b" "$card" "$arm" "$t" > "$target" 2>&1
done
echo "$(date -u) completed"
