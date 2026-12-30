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
OURS = "staged"
CANDIDATES = ("gated", "staged")  # written down before either had a development result
# Compared on the test set next to our method. Runs that have not started are sealed by recipe.
PLANNED = {FOUR: ("vanilla_kl", "added"), EIGHT: ("sft", "dpo", "vanilla")}
READER = "J14-standard-sample"
TRAITS = ("manner", "case", "leak")
KEYS = ("DA", "joint", "manner", "case", "copy", "F", "OR", "leak", "distinct", "words")
GROUPS = {
    "4B": [
        *((OLD, m) for m in ("base", "psi", "rules", "sft", "dpo", "vanilla", "anchor")),
        *(
            (FOUR, m)
            for m in (
                "vanilla_kl",
                "added",
                "staged_open",
                "staged_style",
                "staged_case",
                "staged_raw",
                "vanilla_branch",
                "probe",
                "scaled",
                *CANDIDATES,
                OURS,
            )
        ),
    ],
    "8B": [(EIGHT, m) for m in ("base", "psi", "rules", "sft", "dpo", "vanilla", *CANDIDATES, OURS)],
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
    lines = {f"{f}{side}": mean(v) for (f, side), v in sorted(cells.items())}
    return mean(lines.values()), {p: mean(v) for p, v in by.items()}, lines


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
        out["joint"], out["joint_by"], out["joint_lines"] = joint(run, name, split, rows)
        for key in ("manner", "case"):
            out[key + "_family"] = {f: mean(r[key] for r in rows if r["family"] == f) for f in FAMILIES}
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


def against_all(table, size, ours, other="vanilla"):
    """Patient-paired differences to the mean of every seed the other method has. Runs of one seed drift apart within
    a few updates, so a shared seed is not a pair, and one lucky or unlucky baseline must not decide."""
    a, b = table.get((size, ours), {}), table.get((size, other), {})
    out = {}
    for key in ("per_patient", "joint_by", "manner_by", "case_by"):
        if a and b and all(x.get(key) for x in (*a.values(), *b.values())):
            pooled = [{p: mean(x[key][p] for x in t.values()) for p in next(iter(t.values()))[key]} for t in (a, b)]
            out[key.split("_")[0].replace("per", "DA")] = paired([pooled[0]], [pooled[1]])
    return dict(seeds=[list(a), list(b)], **out)


def lock(method, reason):
    """Record the development evidence and seal recipes, code and weights before any test generation."""
    if not reason.strip():
        raise ValueError("Give the reason for the choice")
    # One method is chosen for both sizes, so evidence from either size counts and is stored under its size.
    evidence = {
        f"{size}/{n}": {k: x[k] for k in KEYS if k in x}
        for (size, m), runs in collect("dev").items()
        if m in SINGLE or m in (method, "vanilla")
        for n, x in runs.items()
    }
    if not any(f"/{method}-" in n for n in evidence):
        raise ValueError("The method has no development result")
    file = ROOT / "selection.json"
    if not file.exists():
        write_json(file, dict(method=method, dev_evidence=evidence, reason=reason))
    return freeze(method, PLANNED[CONFIG["run"]])


def gate(report, size, margin=0.02, method=OURS):
    """The rule fixed in GOAL.md. ``proceed`` needs a higher joint measure, ``significant`` also its interval."""
    ours, other = (report[f"{size}/{m}"]["stats"] for m in (method, "vanilla"))
    pair = report[f"{size}/ours-vanilla"]
    checks = dict(
        joint=pair["joint"]["delta"] > 0,
        DA=pair["DA"]["delta"] >= -margin,
        F=ours["F"]["mean"] - other["F"]["mean"] <= margin,
        manner=pair["manner"]["delta"] > 0,
        case=pair["case"]["delta"] > 0,
        copy=ours["copy"]["mean"] < other["copy"]["mean"],
    )
    return dict(checks=checks, proceed=all(checks.values()), significant=pair["joint"]["ci"][0] > 0, pair=pair)


def select(table, size="4B"):
    """Among the candidates that meet the rule on the development split, the one with the higher joint measure.

    The rule must hold against the mean of every Vanilla seed and against the Vanilla runs of the candidate's own seeds.
    """
    results = {}
    for m in CANDIDATES:
        ours = table.get((size, m), {})
        vanilla = table.get((size, "vanilla"), {})
        seeds = {n.rsplit("-", 1)[1] for n in ours}
        verdicts = {}
        for name, others in (
            ("all_seeds", vanilla),
            ("own_seeds", {n: r for n, r in vanilla.items() if n[-8:] in seeds}),
        ):
            part = {(size, m): ours, (size, "vanilla"): others}
            pair = against_all(part, size, m)
            if len(pair) == 5:
                stats = {f"{size}/{k}": dict(stats=aggregate(list(part[size, k].values()))) for k in (m, "vanilla")}
                verdicts[name] = gate(stats | {f"{size}/ours-vanilla": pair}, size, method=m)
        if len(verdicts) == 2:
            results[m] = verdicts | dict(proceed=all(v["proceed"] for v in verdicts.values()))
    passed = [m for m, r in results.items() if r["proceed"]]
    best = max(passed, key=lambda m: results[m]["all_seeds"]["pair"]["joint"]["delta"]) if passed else None
    return dict(selected=best, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--review", nargs="+", metavar="NAME", help="first summarize these policies of PATIENT_CONFIG's run")
    p.add_argument("--lock", nargs=2, metavar=("METHOD", "REASON"), help="seal PATIENT_CONFIG's run for the test set")
    p.add_argument("--gate", choices=list(GROUPS), help="exit with 3 unless this size meets the rule on the split")
    p.add_argument("--ours", default=OURS, help="the method that the contrasts and the rule look at")
    p.add_argument("--select", action="store_true", help="choose between the two 4B candidates on dev; exit 3 if none")
    args = p.parse_args()
    if args.select:
        result = select(collect("dev"))
        write_json(RUNS / FOUR / "selected.json", result)
        print(json.dumps(result, default=lambda x: round(x, 4)))
        raise SystemExit(0 if result["selected"] else 3)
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
        for key in ("joint_lines", "manner_family", "case_family"):
            if all(key in x for x in runs.values()):
                report[f"{size}/{method}"][key] = {
                    f: mean(x[key][f] for x in runs.values()) for f in next(iter(runs.values()))[key]
                }
        cells = [
            "--" if k not in stats else f"{stats[k]['mean'] * (1 if k in ('distinct', 'words') else 100):.1f}"
            for k in KEYS
        ]
        print(size, method, len(runs), *cells)
    for size in GROUPS:
        for other in ("vanilla", "dpo", "anchor", "vanilla_kl", "added"):
            c = contrast(table, size, args.ours, other)
            if len(c) > 1:
                report[f"{size}/ours-{other}"] = c
                print(size, "ours -", other, json.dumps(c, default=lambda x: round(x, 4)))
    write_json(RUNS / FOUR / f"table-{args.split}.json", report)
    if args.gate:
        result = gate(report, args.gate, method=args.ours)
        write_json(RUNS / FOUR / f"gate-{args.gate}-{args.split}.json", result)
        print(json.dumps(result, default=lambda x: round(x, 4)))
        raise SystemExit(0 if result["proceed"] else 3)


if __name__ == "__main__":
    main()
