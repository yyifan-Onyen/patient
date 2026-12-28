"""One table for both policy sizes: reaction to the clinician, recognition of the patient, and errors.

Runs live in several folders. The 12-21 folder keeps the 4B baselines, ``cross-4b`` and ``cross-8b`` the new runs.
The over-reaction threshold stays the one calibrated on the untrained 4B patient.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import read_json, write_json
from patientrsi.evaluate import freeze
from patientrsi.online import target
from patientrsi.protocol import CONFIG, ROOT, SEEDS, K

from .acl_review import review
from .acl_stats import aggregate, paired

RUNS = Path(CONFIG["paths"]["runs"])
OLD, FOUR, EIGHT = "acl21", "cross-4b", "cross-8b"
OURS = "ranked"
READER = "J14-standard-sample"
TRAITS = ("manner", "case", "leak")
KEYS = ("DA", "joint", "manner", "case", "copy", "F", "OR", "leak", "distinct", "words")
GROUPS = {
    "4B": [
        *((OLD, m) for m in ("base", "psi", "rules", "sft", "dpo", "vanilla", "anchor")),
        *((FOUR, m) for m in ("vanilla_kl", "added", "ranked_style", "ranked_case", "ranked_raw", "scaled", OURS)),
    ],
    "8B": [(EIGHT, m) for m in ("base", "psi", "rules", "sft", "dpo", "vanilla", OURS)],
}
SINGLE = ("base", "psi", "rules")


def joint(run, name, split, rows):
    """Share of audited replies that react as intended, fit the case and are recognized in both manner and case.

    Averages over patients, then the six families and both clinician lines equally. Chance recognition gives 1/16.
    """
    seen = {(r["item"], r["side"]): r["manner"] and r["case"] for r in rows}
    folder = RUNS / run / "evaluation" / split / name / "core" / READER
    cells, by = {}, {}
    for r in (r for f in sorted(folder.glob("record-*.json")) for r in read_json(f)["result"]["records"]):
        if r["family"] == NULL:
            continue
        item = dict(family=r["family"], base_family=r["base_family"], pole=None)
        for i, ok in zip(r["audited"], r["faithful"], strict=True):
            side = "a" if i < K else "b"
            value = target(item, side, (r["m_a"] + r["m_b"])[i]) * ok * seen[r["item_id"], side]
            cells.setdefault((r["family"], side), []).append(value)
            by.setdefault(r["patient_id"], []).append(value)
    if len(cells) != 2 * len(FAMILIES):
        raise ValueError(f"Incomplete families: {run}/{name}")
    return mean(map(mean, cells.values())), {p: mean(v) for p, v in by.items()}


def load(run, name, split):
    """Behavior summary and trait reading of one policy, or None if either is missing."""
    behavior = RUNS / run / "summary" / split / READER / "core" / f"{name}.json"
    traits = RUNS / run / "evaluation" / split / name / "core" / "traits-J14.json"
    if not behavior.exists():
        return None
    out = read_json(behavior)
    if traits.exists():
        rows = read_json(traits)["result"]
        for key in TRAITS:
            part = [r for r in rows if key != "leak" or r["family"] != "R5"]
            out[key] = mean(r[key] for r in part)
            by = {}
            for r in part:
                by.setdefault(r["patient"], []).append(r[key])
            out[key + "_by"] = {p: mean(v) for p, v in by.items()}
        out["joint"], out["joint_by"] = joint(run, name, split, rows)
    return out


def collect(split):
    table = {}
    for size, methods in GROUPS.items():
        for run, method in methods:
            names = [method] if method in SINGLE else [f"{method}-{s}" for s in SEEDS]
            found = {n: x for n in names if (x := load(run, n, split))}
            if found:
                table[size, method] = found
    return table


def contrast(table, size, ours=OURS, other="vanilla"):
    """Patient-paired differences over the training seeds both methods have."""
    a, b = table.get((size, ours), {}), table.get((size, other), {})
    seeds = [s for s in SEEDS if f"{ours}-{s}" in a and f"{other}-{s}" in b]
    out = {}
    for key in ("per_patient", "joint_by", "manner_by", "case_by"):
        pairs = [(a[f"{ours}-{s}"].get(key), b[f"{other}-{s}"].get(key)) for s in seeds]
        if pairs and all(x and y for x, y in pairs):
            out[key.split("_")[0].replace("per", "DA")] = paired(*map(list, zip(*pairs, strict=True)))
    return dict(seeds=seeds, **out)


def lock(method, reason):
    """Record the development evidence and seal recipes, code and weights before any test generation."""
    if not reason.strip():
        raise ValueError("Give the reason for the choice")
    table = collect("dev")
    size = {FOUR: "4B", EIGHT: "8B"}[CONFIG["run"]]
    evidence = {
        n: {k: x[k] for k in KEYS if k in x}
        for (s, m), runs in table.items()
        if s == size and (m in SINGLE or m in (method, "vanilla"))
        for n, x in runs.items()
    }
    if not any(n.startswith(method + "-") for n in evidence):
        raise ValueError("The method has no development result")
    file = ROOT / "selection.json"
    if not file.exists():
        write_json(file, dict(method=method, dev_evidence=evidence, reason=reason))
    trained = [m for m in ("sft", "dpo", "vanilla") if any((ROOT / f"{m}-{s}" / "spec.json").exists() for s in SEEDS)]
    return freeze(method, tuple(trained))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--review", nargs="+", metavar="NAME", help="first summarize these policies of PATIENT_CONFIG's run")
    p.add_argument("--lock", nargs=2, metavar=("METHOD", "REASON"), help="seal PATIENT_CONFIG's run for the test set")
    args = p.parse_args()
    if args.lock:
        print("Sealed", list(lock(*args.lock)["models"]))
        return
    if args.review:
        value = read_json(RUNS / OLD / "summary/dev" / READER / "core/base.json")["threshold"]
        for name in args.review:
            review(args.split, name, READER, value=value)
    table = collect(args.split)
    print("size method seeds", *KEYS)
    report = {}
    for (size, method), runs in table.items():
        stats = aggregate(list(runs.values()))
        report[f"{size}/{method}"] = dict(seeds=list(runs), stats=stats)
        cells = [
            "--" if k not in stats else f"{stats[k]['mean'] * (1 if k in ('distinct', 'words') else 100):.1f}"
            for k in KEYS
        ]
        print(size, method, len(runs), *cells)
    for size in GROUPS:
        for other in ("vanilla", "dpo", "anchor", "vanilla_kl", "added"):
            c = contrast(table, size, other=other)
            if len(c) > 1:
                report[f"{size}/ours-{other}"] = c
                print(size, "ours -", other, json.dumps(c, default=lambda x: round(x, 4)))
    write_json(RUNS / FOUR / f"table-{args.split}.json", report)


if __name__ == "__main__":
    main()
