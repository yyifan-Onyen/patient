"""Measures of a policy from its stored readings, and comparisons between methods.

bash scripts/run.sh analysis.results [--split test] [--judge oss_20b]
"""

import argparse
from collections import defaultdict
from functools import cache
from statistics import mean, stdev

import numpy as np

from ocd_bench import metrics
from ocd_bench.spec import NULL
from ocd_bench.store import read_json
from patientrsi.evaluate import design, load_replies, store
from patientrsi.protocol import SEEDS, K
from patientrsi.rewards import target

MEASURES = ("DA", "manner", "classifier", "case", "joint", "F", "OR", "words")
ROUNDS = 10000


def seeds(folder, method):
    return [f"{folder}/{method}-{s}" for s in SEEDS]


# Row of a table -> the policies behind it, by size. Earlier runs keep the names of their folders (legacy/v6).
POLICIES = {
    "4b": {
        "untrained": ["acl21/base"],
        "rules": ["acl21/rules"],
        "sft": seeds("acl21", "sft"),
        **{m: seeds("reaction-4b", m) for m in ("dpo", "similarity", "reaction", "identity", "merged", "half")},
        **{m: seeds("reaction-4b", m) for m in ("unchecked", "kl", "remind")},
        "reaction_other": seeds("acl21", "vanilla"),  # judged by Qwen3-8B
        "identity_other": seeds("cross-4b-sum", "balanced"),
        "merged_other": seeds("cross-4b-sum", "sum50_75"),
    },
    "8b": {
        "untrained": ["cross-8b/base"],
        "rules": ["cross-8b/rules"],
        "sft": seeds("cross-8b", "sft"),
        **{m: seeds("reaction-8b", m) for m in ("dpo", "similarity", "reaction", "identity", "merged", "half")},
        "reaction_other": seeds("cross-8b", "vanilla"),  # judged by gpt-oss-20b
        "identity_other": seeds("cross-8b-sum", "balanced"),
        "merged_other": seeds("cross-8b-sum", "sum50_75"),
    },
}


def readings(split, policy, judge, part="core"):
    files = sorted((store(split, policy, part) / f"read-{judge}").glob("*.json"))
    parts = [read_json(f)["result"] for f in files]
    records = [r for p in parts for r in p["records"]]
    if [r["item_id"] for r in records] != [it["item_id"] for it in design(split, part)[1]]:
        raise FileNotFoundError(f"{split} {policy} is not read by {judge}")
    return records, [r for p in parts for r in p.get("speaker", [])]


@cache
def threshold(judge):
    """Over-reaction beyond chance: the 95% quantile of |win rate - 1/2| between two draws for the same prompt, from
    the untrained 4B policy on the development cases."""
    lines = defaultdict(list)
    for part in ("core", "slots"):
        by = {r["item_id"]: r for r in readings("dev", "acl21/base", judge, part)[0]}
        for it in design("dev", part)[1]:
            for side in "ab":
                key = (it["patient_id"], it["base_family"], str(it["prefix"]), it["line_" + side])
                lines[key].append(by[it["item_id"]]["m_" + side])
    repeats = [metrics.ps(v[0], v[1], 1) for v in lines.values() if len(v) > 1]
    return metrics.eta(repeats)


def joint(records, speaker):
    """Per patient and overall: the audited reply reacts as intended, fits the case and is recognized in both ways.

    The six practices and both lines count equally. Guessing the speaker gives 1/16 of the reaction score."""
    known = {(r["item"], r["side"]): (r["reply"] % (2 * K), r["manner"] and r["case"]) for r in speaker}
    cells, patients = defaultdict(list), defaultdict(list)
    for r in records:
        if r["family"] == NULL:
            continue
        item = dict(family=r["family"], base_family=r["base_family"])
        for side in "ab":
            i, recognized = known[r["item_id"], side]
            score = target(item, side, (r["m_a"] + r["m_b"])[i]) * r["faithful"][i] * recognized
            cells[r["family"], side].append(score)
            patients[r["patient_id"]].append(score)
    return mean(mean(v) for v in cells.values()), {p: mean(v) for p, v in patients.items()}


def by_patient(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r["patient"]].append(r[key])
    return {p: mean(v) for p, v in out.items()}


@cache
def measure(split, policy, judge):
    """All measures of one policy, with the values per patient under ``by``."""
    from .classifier import classify

    records, speaker = readings(split, policy, judge)
    replies = load_replies(split, policy)[2]
    contrasts = defaultdict(list)
    for r in records:
        if r["family"] != NULL:
            contrasts[r["patient_id"]].append(r["ps"])
    audited = {(r["item"], r["side"]): r["reply"] % (2 * K) for r in speaker}
    fits = [r["faithful"][audited[r["item_id"], side]] for r in records for side in "ab"]
    total, joint_by = joint(records, speaker)
    by = dict(
        DA={p: mean(v) for p, v in contrasts.items()},
        manner=by_patient(speaker, "manner"),
        case=by_patient(speaker, "case"),
        classifier=classify(split, policy),
        joint=joint_by,
    )
    return dict(
        DA=metrics.da(records),
        families=metrics.family_ps(records),
        sides=metrics.side_means(records),
        manner=mean(r["manner"] for r in speaker),
        case=mean(r["case"] for r in speaker),
        classifier=mean(by["classifier"].values()),
        joint=total,
        F=1 - mean(fits),
        OR=metrics.over_reaction(records, threshold(judge)),
        words=mean(len(r["text"].split()) for r in replies),
        by=by,
    )


def group(size, row, split="test", judge="oss_20b"):
    """The measures of every seed of a row that has been read."""
    out = []
    for policy in POLICIES[size][row]:
        try:
            out.append(measure(split, policy, judge))
        except FileNotFoundError:
            continue
    return out


def difference(ours, other, key, seed=21):
    """Mean difference over patients with a 95% bootstrap interval. Seeds are averaged first, so the interval covers
    the choice of patients and not the variation of training."""
    ids = sorted(ours[0]["by"][key])
    a, b = (np.array([[run["by"][key][p] for p in ids] for run in runs]).mean(0) for runs in (ours, other))
    draws = np.random.default_rng(seed).integers(0, len(ids), (ROUNDS, len(ids)))
    low, high = np.quantile((a - b)[draws].mean(1), [0.025, 0.975])
    return float((a - b).mean()), float(low), float(high)


def lost(run, untrained):
    """The rule for a lost manner of speaking, fixed before any reading (docs/experiment/2026-12-30_reaction.md)."""
    return difference([run], [untrained], "manner")[2] < 0 and run["classifier"] < untrained["classifier"]


def spread(runs, key):
    values = [r[key] for r in runs]
    return mean(values), stdev(values) if len(values) > 1 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--judge", default="oss_20b")
    args = p.parse_args()
    for size, rows in POLICIES.items():
        print(f"\n{size} {args.split} {args.judge}\n{'':16s}n  " + "".join(f"{m:>13s}" for m in MEASURES) + "  lost")
        untrained = group(size, "untrained", args.split, args.judge)
        for row in rows:
            runs = group(size, row, args.split, args.judge)
            if not runs:
                continue
            cells = []
            for m in MEASURES:
                value, sd = spread(runs, m)
                scale = 1 if m == "words" else 100
                cells.append(f"{scale * value:7.1f}" + (f" ±{scale * sd:4.1f}" if sd is not None else " " * 6))
            print(f"{row:16s}{len(runs)}  " + "".join(cells) + f"  {sum(lost(r, untrained[0]) for r in runs)}")


if __name__ == "__main__":
    main()
