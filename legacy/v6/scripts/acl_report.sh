#!/usr/bin/env bash
# Recreate the quantitative tables from this run's completed v6 readings. Old methods print as Paired GRPO.
# The main table and the lineup ablation come from analysis.cross_tables, which needs the report of analysis.cross.
# Prose in docs/paper is written by hand, and no command here overwrites it.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
export CUDA_VISIBLE_DEVICES="" CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
for target in "$OCD_PY" "$CUDA_HOME" "$LD_PRELOAD"; do
    case "$(readlink -f "$target")/" in "$OCD_RUNTIME_ENV"/*) ;; *) exit 2 ;; esac
done
if [[ "${1:-}" == late ]]; then
    # Only what changes when a late reading arrives. acl_length is left out: the draws of intervention 3 after update 50
    # belong to its resumed run, so its row of the groups table would mix two runs.
    jobs=()
    for module in acl_interchange cross_tables cross_curves cross_change acl_manner cross_three cross_repeat "recheck --table" "coin --table" listener stage_report tradeoff_eight opening_table eight_values runs_table paths second_table "unseen --table" unseen_figure; do
        # shellcheck disable=SC2086
        "$OCD_PY" -m analysis.$module > /dev/null 2> >(grep -v Warn >&2) & jobs+=("$!")
    done
    for job in "${jobs[@]}"; do wait "$job"; done
    "$OCD_PY" -m analysis.cross_three
    LD_PRELOAD="" bash scripts/package_paper.sh
    exit
fi
phase=all
case "${1:-}" in primary|variants|all) phase="$1"; shift ;; esac
method=$("$OCD_PY" -c 'from patientrsi.protocol import ROOT
from ocd_bench.store import read_json
print(read_json(ROOT / "freeze.json")["result"]["selection"]["method"])')
policies=(base psi rules q8)
variants=(paired-20261207 anchor-20261207 absolute-20261207 direct-20261207 separate-20261207 no_veto-20261207 silent-20261207 replace-20261207)
for arm in sft dpo vanilla "$method"; do
    for seed in 20261207 20261208 20261209; do policies+=("$arm-$seed"); done
done
if [[ "$phase" != variants ]]; then
    "$OCD_PY" -m analysis.acl_review "${policies[@]}" --split test --coverage core --protocol J14-standard-sample
    "$OCD_PY" -m analysis.acl_review "${policies[@]}" --split dev --coverage full --protocol J14-standard-sample
    "$OCD_PY" -m analysis.acl_review "${policies[@]}" --split dev --coverage core --protocol J14-standard-sample
    "$OCD_PY" -m analysis.acl_review "${policies[@]}" --split dev --coverage core --protocol J8-standard-sample
    "$OCD_PY" -m analysis.acl_verify "${policies[@]}" --split test
    "$OCD_PY" -m analysis.acl_verify "${policies[@]}" --split dev --coverage full
    "$OCD_PY" -m analysis.acl_verify "${policies[@]}" --split dev --protocol J8-standard-sample
    "$OCD_PY" -m analysis.acl_nulls paired-20261207 anchor-20261207
    "$OCD_PY" -m analysis.acl_cues
    "$OCD_PY" -m analysis.acl_detail --report "$method"
    "$OCD_PY" -m analysis.acl_clarification --method "$method"
    "$OCD_PY" -m analysis.acl_tables --method "$method" --coverage core --phase primary
    "$OCD_PY" -m analysis.acl_prompts
    "$OCD_PY" -m analysis.acl_figures --method "$method"
    "$OCD_PY" -m analysis.acl_cases --method "$method"
    "$OCD_PY" -m analysis.acl_instructions --method "$method" --seeds 20261207 20261209
    "$OCD_PY" -m analysis.acl_disclosure --method "$method"
    "$OCD_PY" -m analysis.acl_reuse --method "$method"
    "$OCD_PY" -m analysis.acl_appendix --method "$method" --judges dev "$@"
    "$OCD_PY" -m analysis.acl_interchange
    "$OCD_PY" -m analysis.acl_length
    "$OCD_PY" -m analysis.cross_tables
    "$OCD_PY" -m analysis.cross_curves
    "$OCD_PY" -m analysis.cross_change
    "$OCD_PY" -m analysis.acl_manner
    "$OCD_PY" -m analysis.cross_three
    "$OCD_PY" -m analysis.cross_repeat
    PATIENT_CONFIG=four.yaml "$OCD_PY" -m analysis.acl_voices
    if [[ "$phase" == primary ]]; then "$OCD_PY" -m analysis.acl_evidence; fi
fi
if [[ "$phase" != primary ]]; then
    "$OCD_PY" -m analysis.acl_review "${variants[@]}" --split dev --coverage core --protocol J14-standard-sample
    "$OCD_PY" -m analysis.acl_verify "${variants[@]}" --split dev
    "$OCD_PY" -m analysis.acl_tables --phase variants
    "$OCD_PY" -m analysis.acl_budgets
    "$OCD_PY" -m analysis.acl_reuse --variants
    "$OCD_PY" -m analysis.acl_trajectory "${variants[@]}" vanilla-20261207
fi
if [[ "$phase" == all ]]; then "$OCD_PY" -m analysis.acl_evidence --full; fi
