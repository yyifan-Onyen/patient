"""Step-8 comparisons (GOAL §4.3 主要比较, §4.4 ablations), written and frozen before any test result.

Every arm is evaluated on the same items, so a paired patient bootstrap applies each resample of patients to both arms
and takes the difference on the same draw: DA (primary), OR (each arm at its own eta) and F. Two-sided bootstrap p:
twice the smaller share of draws on either side of 0 (at least 1 / rounds). The main comparisons (PatientRSI against
Rules-in-prompt, PATIENT-Psi-style prompt, SFT, GRPO and One-shot) are Holm-adjusted; the ablations only get intervals.

Usage: ``python -m analysis.compare <runs>/<evaluation run> --arm-a patientrsi --arm-b <arm> [...]``, or import.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench.metrics import quantile
from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import read_json, read_jsonl

MAIN = ("qwen3_4b_rules", "qwen3_4b_psi", "sft", "grpo", "oneshot")
ABLATIONS = ("oneshot", "absolute", "nonull")


def per_patient(records: list[dict[str, Any]], eta: float) -> dict[str, dict[str, Any]]:
    """Per patient: mean PS per family, and (hits, total) of over-reaction and unfaithful replies."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by[r["patient_id"]].append(r)
    out = {}
    for p, rs in by.items():
        fam: dict[str, list[float]] = defaultdict(list)
        nulls = []
        for r in rs:
            (nulls if r["family"] == NULL else fam[r["family"]]).append(r["ps"])
        out[p] = {
            "ps": {f: mean(v) for f, v in fam.items()},
            "OR": (sum(abs(x - 0.5) > eta for x in nulls), len(nulls)),
            "F": (sum(not ok for r in rs for ok in r["faithful"]), sum(len(r["faithful"]) for r in rs)),
        }
    return out


def statistics(table: dict[str, dict[str, Any]], counts: dict[str, int]) -> dict[str, float | None]:
    """DA, OR and F of one resample (``counts``: patient -> times drawn), as ``ocd_bench.metrics`` defines them."""
    per = []
    for f in FAMILIES:
        pairs = [(c, table[p]["ps"][f]) for p, c in counts.items() if f in table[p]["ps"]]
        total = sum(c for c, _ in pairs)
        per.append(sum(c * v for c, v in pairs) / total if total else None)
    out: dict[str, float | None] = {"DA": mean(per) if all(v is not None for v in per) else None}  # type: ignore[arg-type]
    for name in ("OR", "F"):
        hits = sum(c * table[p][name][0] for p, c in counts.items())
        total = sum(c * table[p][name][1] for p, c in counts.items())
        out[name] = hits / total if total else None
    return out


def paired(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    eta_a: float,
    eta_b: float,
    rounds: int = 10_000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Arm a minus arm b for DA, OR and F: point value, 95% interval and two-sided bootstrap p."""
    ta, tb = per_patient(records_a, eta_a), per_patient(records_b, eta_b)
    patients = sorted(ta)
    if patients != sorted(tb):
        raise ValueError("paired comparison needs the same patients in both arms")
    full = dict.fromkeys(patients, 1)
    point = {k: statistics(ta, full)[k] - statistics(tb, full)[k] for k in ("DA", "OR", "F")}  # type: ignore[operator]
    draws: dict[str, list[float]] = defaultdict(list)
    rng = random.Random(seed)
    for _ in range(rounds):
        counts: dict[str, int] = defaultdict(int)
        for p in rng.choices(patients, k=len(patients)):
            counts[p] += 1
        sa, sb = statistics(ta, counts), statistics(tb, counts)
        for k in ("DA", "OR", "F"):
            if sa[k] is not None and sb[k] is not None:
                draws[k].append(sa[k] - sb[k])  # type: ignore[operator]
    out = {}
    for k, values in draws.items():
        below = sum(v <= 0 for v in values) / len(values)
        above = sum(v >= 0 for v in values) / len(values)
        out[k] = {
            "diff": point[k],
            "ci95": [quantile(values, 0.025), quantile(values, 0.975)],
            "p": max(min(1.0, 2 * min(below, above)), 1 / len(values)),
            "draws": len(values),
        }
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    adjusted, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def load(run: Path, arm: str) -> tuple[list[dict[str, Any]], float]:
    records = read_jsonl(run / arm / "records.jsonl")
    eta = float(read_json(run / arm / "summary.json")["result"]["eta"])
    return records, eta


def compare(run: Path, arm_a: str, others: list[str], rounds: int = 10_000, seed: int = 0) -> dict[str, Any]:
    ra, ea = load(run, arm_a)
    out = {}
    for b in others:
        rb, eb = load(run, b)
        out[b] = paired(ra, rb, ea, eb, rounds, seed)
    adjusted = holm({b: out[b]["DA"]["p"] for b in others})
    for b in others:
        out[b]["DA"]["p_holm"] = adjusted[b]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--arm-a", default="patientrsi")
    parser.add_argument("--arm-b", action="append", help="default: the main comparisons")
    parser.add_argument("--rounds", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    result = compare(args.run, args.arm_a, args.arm_b or list(MAIN), args.rounds, args.seed)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
