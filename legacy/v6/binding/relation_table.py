"""Audit and typeset all registered CarryKV differences and reader scores."""

import csv
from argparse import ArgumentParser
from math import isclose
from pathlib import Path

import numpy as np

from . import relation_scores as study
from . import relation_verify as grade
from . import retention as data
from . import retention_lock as plan
from .freeze import hashof, load

PAPER = Path("docs/paper/binding")
NAMES = {
    "carry": "List",
    "overlap": "Words",
    "bridge": "Spans",
    "repeat-bridge": "Reread spans",
    "match": "Table",
    "nearest": "Nearest",
    "rotate": "Rotated",
    "cue": "Cue",
    "cue-rotate": "Wrong cue",
    "given": "Supplied",
    "unscoped": "Whole prompt",
}


def checked(z):
    split = z["split"]
    assert z["source"] == plan.check()
    assert z["code"] == data.identity(study.__file__)
    assert z["checks"] == data.identity(grade.__file__)
    f = data.HERE / "analysis" / split / (hashof(z) + ".json")
    assert z == load(f)
    n = data.COUNT[split]
    table = z["inference"]
    assert (table["pairs"], table["n"], table["seed"]) == (n, plan.N, plan.SEED)
    a = table["differences"]
    if split != "dev":
        assert [(v["a"], v["b"]) for v in a] == study.compare(split)
    for s in z["scores"].values():
        for name, v in s.items():
            assert -1.0e-10 <= v <= 1.0 + 1.0e-10
            den = n * (1 if name == "complete" else 2 if name in ("changed", "same") else 4)
            assert abs(den * v - round(den * v)) < 1.0e-10
        assert s["complete"] <= min(s["changed"], s["same"])
        assert s["changed"] <= s["accuracy"] and s["same"] <= s["retained"]
        assert s["complete"] >= 2 * (s["same"] + s["changed"]) - 3 - 1.0e-10
    for ci, group in table["coverage"].items():
        fail = (1.0 - float(ci)) / (5 * len(a))
        assert isclose((1.0 - group["escape"]) ** n, fail, rel_tol=1.0e-10)
        for d, (lo, hi) in zip(a, group["limits"], strict=True):
            values = d["table"]
            assert len(values) == 5 and sum(values) == n
            assert d["wins"] == sum(values[3:]) and d["losses"] == sum(values[:2]) and d["ties"] == values[2]
            assert d["constant"] == (max(values) == n)
            shift = sum(v * (i - 2) for i, v in enumerate(values)) / (2 * n)
            assert abs(shift - d["mean"]) < 1.0e-12
            left = z["scores"][d["a"]]["changed"]
            right = z["scores"][d["b"]]["changed"]
            assert abs(shift - left + right) < 1.0e-12
            assert -1.0 <= lo <= shift + 1.0e-12 and shift - 1.0e-12 <= hi <= 1.0
            if d["constant"]:
                low = shift - group["escape"] * (1 + shift)
                high = shift + group["escape"] * (1 - shift)
            else:
                low = shift - d["sd"] * group["critical"]
                high = shift + d["sd"] * group["critical"]
            np.testing.assert_allclose((lo, hi), np.clip([low, high], -1, 1), atol=1.0e-13)
    return hashof(z)


def read(split):
    obs = study.analyze(split)
    print("Confirmed", split, checked(obs))
    return obs


def latex_row(cells):
    return " & ".join(cells) + r" \\"


def summary(all_rows):
    top = []
    for b in plan.SIZES:
        for split in plan.SPLITS:
            top.append(r"\multicolumn{3}{c}{" + str(b) + "B, " + ("Controlled B" if split == "B" else "NatRel") + "}")
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{12}{r}@{}}\toprule",
        latex_row(["", *top]),
        "".join(r"\cmidrule(lr){" + f"{i}-{i + 2}" + "}" for i in (2, 5, 8, 11)),
        latex_row(["Read from", *(["Change", "Keep", "Eight"] * 4)]),
        r"\midrule",
    ]
    for method in plan.FIRST + plan.SECOND:
        if method in ("match", "cue"):
            lines.append(r"\addlinespace[3pt]")
        cells = [NAMES[method]]
        for b in plan.SIZES:
            for split in plan.SPLITS:
                t = all_rows[split]["scores"][f"{b}/{method}"]
                cells.extend(f"{100 * t[s]:.1f}" for s in ("changed", "same", "complete"))
        lines.append(latex_row(cells))
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"""\caption{Frozen Qwen3 readers on 200 B and 120 NatRel pairs. Change and Keep require answering
the same question in both histories. Eight requires all answers on both histories to be correct.
All scores are percentages. The first block uses list states, selected history states or a fresh encoding
of selected words. The second shows the reader a mapping. The third modifies what the model sees
while encoding the list. Results are from our runs.}
\label{tab:retention-net}\end{table*}""",
        ]
    )
    return "\n".join(lines) + "\n"


def contrast(all_rows):
    lines = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}\toprule",
        r"& & \multicolumn{3}{c}{Controlled B} & \multicolumn{3}{c}{NatRel}\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        latex_row(["Reader", "Comparison", "W/T/L", r"$\Delta$", "Interval", "W/T/L", r"$\Delta$", "Interval"]),
        r"\midrule",
    ]
    for i, (key, ref) in enumerate(study.compare("B")):
        size, a = key.split("/")
        other, b = ref.split("/")
        assert size == other
        if i in (7, 14):
            lines.append(r"\midrule")
        cells = [
            ("Lookup" if size == "lookup" else size + "B") if i in (0, 7, 14) else "",
            NAMES[a] + " vs. " + NAMES[b],
        ]
        for split in plan.SPLITS:
            info = all_rows[split]["inference"]
            row = info["differences"][i]
            assert (row["a"], row["b"]) == (key, ref)
            lo, hi = info["coverage"]["0.975"]["limits"][i]
            marker = r"^{*}" if row["constant"] else ""
            cells.extend(
                [
                    f"{row['wins']}/{row['ties']}/{row['losses']}",
                    "$" + format(100 * row["mean"], ".2f") + "$",
                    "$[" + format(100 * lo, ".2f") + r",\," + format(100 * hi, ".2f") + "]" + marker + "$",
                ]
            )
        lines.append(latex_row(cells))
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"""\caption{Paired differences on questions whose answers change. W/T/L counts history pairs
with more, equal or fewer successes on the two questions. Differences are in percentage points.
Intervals are simultaneous within each dataset, splitting the 5\% error budget between the bootstrap
and the bound for constant observed differences ($*$).}
\label{tab:retention-ci}\end{table*}""",
        ]
    )
    return "\n".join(lines) + "\n"


def archive(rows):
    base = data.HERE / "analysis" / "export"
    base.mkdir(parents=True, exist_ok=True)
    fields = ["a", "b", "wins", "ties", "losses", "mean", "sd", "constant"]
    with (base / "contrasts.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "set",
                "id",
                *fields,
                *[f"{key}_{side}" for key in ("point", "family95", "joint95") for side in ("lo", "hi")],
            ]
        )
        for split, obs in rows.items():
            a = obs["inference"]
            for j, t in enumerate(a["differences"]):
                w.writerow(
                    [
                        split,
                        hashof(obs),
                        *[t[k] for k in fields],
                        *t["individual"],
                        *a["coverage"]["0.95"]["limits"][j],
                        *a["coverage"]["0.975"]["limits"][j],
                    ]
                )
    with (base / "scores.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        cols = ["changed", "same", "accuracy", "retained", "complete"]
        w.writerow(["set", "id", "origin", "size", "reader", *cols])
        for split, obs in rows.items():
            for key, v in obs["scores"].items():
                w.writerow([split, hashof(obs), "local", *key.split("/"), *[v[c] for c in cols]])
            for size, refs in obs["archive"].items():
                for m, v in refs.items():
                    w.writerow([split, hashof(obs), "released", size, m, *[v[c] for c in cols]])
            print(split, obs["parity"])
            for g, v in obs["costs"].items():
                print(g, v["identical"], v["lengths"], v["times"])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("dev", "B", "nat", "both"))
    args = p.parse_args()
    if args.mode != "both":
        read(args.mode)
    else:
        z = {split: read(split) for split in plan.SPLITS}
        s = summary(z)
        t = contrast(z)
        archive(z)
        (PAPER / "memory-table.tex").write_text(s)
        (PAPER / "memory-diff.tex").write_text(t)
