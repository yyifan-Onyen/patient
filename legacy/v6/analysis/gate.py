"""Development-split gate of the core question (GOAL §4.2 "两步使用"): the pre-registered table, applied mechanically.

Usage: ``python -m analysis.gate <runs>/<core_dev run>``; reads ``<arm>/summary.json`` of the arms qwen3_4b (required),
qwen3_8b and qwen3_4b_rules, prints the decision as JSON. The thresholds are those written in GOAL §4.2 before any
result was seen; this file only encodes them.
"""

import argparse
import json
from pathlib import Path
from typing import Any

HOLDS_UPPER = 0.70  # row 1: upper end of the 95% interval of the untrained 4B's DA
HOLDS_PS = 0.70  # row 1: a family "does not respond" below this PS
HOLDS_FAMILIES = 4  # row 1: at least this many such families
STOP_DA = 0.75  # row 2 (untrained 4B), row 4 (rules-in-prompt), row 5 (untrained 8B)
EXPLORATORY_PS = 0.85  # row 3: families at or above this PS are reported as exploratory
GUARD = 0.03  # row 4: OR and F of rules-in-prompt not worse than the untrained 4B by more than 3 points


def decide(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    base = arms["qwen3_4b"]
    da, upper = base["DA"], base["ci95"]["DA"][1]
    ps = base["PS"]
    not_responding = sorted(f for f, v in ps.items() if v < HOLDS_PS)
    if da >= STOP_DA:
        outcome, row = "stop", 2
        action = (
            "no training; make the contrasts subtler and rerun once; if DA stays >= 0.75 the paper turns to evaluation"
        )
        train_families = []
    elif upper < HOLDS_UPPER and len(not_responding) >= HOLDS_FAMILIES:
        outcome, row = "train", 1
        action = "the core question holds; train"
        train_families = sorted(ps)
    else:
        outcome, row = "partial", 3
        action = "families with PS >= 0.85 become exploratory; the other families go into training"
        train_families = sorted(f for f, v in ps.items() if v < EXPLORATORY_PS)
    notes = []
    rules = arms.get("qwen3_4b_rules")
    if (
        outcome != "stop"
        and rules
        and rules["DA"] >= STOP_DA
        and rules["OR"] - base["OR"] <= GUARD
        and rules["F"] - base["F"] <= GUARD
    ):
        notes.append(
            "row 4: rules-in-prompt reaches DA >= 0.75 without OR or F worse by > 3 points; train as planned, "
            "main line becomes 'training is more stable and faithful than prompting'"
        )
    larger = arms.get("qwen3_8b")
    if outcome == "train" and larger and larger["DA"] >= STOP_DA:
        notes.append(
            "row 5: the untrained 8B reaches DA >= 0.75; train as planned, core question narrowed to smaller "
            "models, 8B reported as the reference upper bound"
        )
    return {
        "outcome": outcome,
        "row": row,
        "action": action,
        "qwen3_4b": {"DA": da, "DA_ci95": base["ci95"]["DA"], "PS": ps, "families_below_0.70": not_responding},
        "train_families": train_families,
        "exploratory_families": sorted(set(ps) - set(train_families)) if outcome == "partial" else [],
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    args = parser.parse_args()
    run = Path(args.run)
    arms = {
        p.parent.name: json.loads(p.read_text())["result"]
        for p in sorted(run.glob("*/summary.json"))
        if (p.parent / "arm.json").exists()
    }
    print(json.dumps(decide(arms), indent=1))


if __name__ == "__main__":
    main()
