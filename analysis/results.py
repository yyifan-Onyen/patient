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
from patientrsi.evaluate import SEEDS, design, load_replies, store
from patientrsi.protocol import SEED, K
from patientrsi.rewards import target

MEASURES = ("DA", "manner", "classifier", "case", "joint", "F", "OR", "words")
ROUNDS = 10000


TRAINED = ("sft", "dpo", "similarity", "reaction", "identity", "merged")
ABLATIONS = {"4b": ("kl", "remind"), "8b": ()}


def policies(size):
    """Row of a table -> policy."""
    folder = f"main-{size}"
    trained = {m: f"{folder}/{m}-{SEED}" for m in (*TRAINED, *ABLATIONS[size])}
    return {"untrained": f"{folder}/base", "rules": f"{folder}/rules"} | trained


POLICIES = {size: policies(size) for size in ("4b", "8b")}


def readings(split, policy, seed, judge, part="core"):
    files = sorted((store(split, policy, seed, part) / f"read-{judge}").glob("*.json"))
    parts = [read_json(f)["result"] for f in files]
    records = [r for p in parts for r in p["records"]]
    if [r["item_id"] for r in records] != [it["item_id"] for it in design(split, part)[1]]:
        raise FileNotFoundError(f"{split} {policy} {seed} is not read by {judge}")
    return records, [r for p in parts for r in p.get("speaker", [])]


@cache
def threshold(judge):
    """Over-reaction beyond chance: the 95% quantile of |win rate - 1/2| between two draws for the same prompt, from
    the untrained 4B policy on the development cases with the first evaluation seed."""
    lines = defaultdict(list)
    for part in ("core", "slots"):
        by = {r["item_id"]: r for r in readings("dev", "main-4b/base", SEEDS[0], judge, part)[0]}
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


def settled(records):
    """Share of the clinician turns after which all K replies react as intended, so that r_react cannot rank them."""
    rows = [(r, dict(family=r["family"], base_family=r["base_family"])) for r in records if r["family"] != NULL]
    return mean(all(target(item, side, m) == 1 for m in r[f"m_{side}"]) for r, item in rows for side in "ab")


def by_patient(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r["patient"]].append(r[key])
    return {p: mean(v) for p, v in out.items()}


def case_by_turn(records, speaker):
    """How often the speaker is recognized after each clinician turn: practice -> (a+, a-)."""
    families, turns = {r["item_id"]: r["family"] for r in records}, defaultdict(list)
    for r in speaker:
        turns[families[r["item"]], r["side"]].append(r["case"])
    return {f: tuple(mean(turns[f, side]) for side in "ab") for f in set(families.values()) - {NULL}}


@cache
def measure(split, policy, seed, judge):
    """All measures of one policy with one evaluation seed, with the values per patient under ``by``."""
    from .classifier import classify

    records, speaker = readings(split, policy, seed, judge)
    replies = load_replies(split, policy, seed)[2]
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
        classifier=classify(split, policy, seed),
        joint=joint_by,
    )
    return dict(
        DA=metrics.da(records),
        families=metrics.family_ps(records),
        sides=metrics.side_means(records),
        manner=mean(r["manner"] for r in speaker),
        case=mean(r["case"] for r in speaker),
        turns=case_by_turn(records, speaker),
        classifier=mean(by["classifier"].values()),
        joint=total,
        settled=settled(records),
        F=1 - mean(fits),
        OR=metrics.over_reaction(records, threshold(judge)),
        words=mean(len(r["text"].split()) for r in replies),
        by=by,
    )


def group(size, row, split="test", judge="oss_20b"):
    """The measures of a row with every evaluation seed, or nothing before all of them are read."""
    try:
        return [measure(split, POLICIES[size][row], seed, judge) for seed in SEEDS]
    except (FileNotFoundError, ValueError):
        return []


def difference(ours, other, key, seed=21):
    """Mean difference over patients with a 95% bootstrap interval. A patient is drawn with the replies of all seeds, so
    the interval covers the choice of patients and not the variation of training."""
    ids = sorted(ours[0]["by"][key])
    a, b = (np.array([[run["by"][key][p] for p in ids] for run in runs]).mean(0) for runs in (ours, other))
    draws = np.random.default_rng(seed).integers(0, len(ids), (ROUNDS, len(ids)))
    low, high = np.quantile((a - b)[draws].mean(1), [0.025, 0.975])
    return float((a - b).mean()), float(low), float(high)


def lost(runs, untrained):
    """In how many evaluation seeds the manner of speaking is lost, by the rule fixed in .agent/GOAL.md."""
    pairs = zip(runs, untrained, strict=True)
    return sum(difference([r], [u], "manner")[2] < 0 and r["classifier"] < u["classifier"] for r, u in pairs)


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
            print(f"{row:16s}{len(runs)}  " + "".join(cells) + f"  {lost(runs, untrained) if untrained else '--'}")


if __name__ == "__main__":
    main()
