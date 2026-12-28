"""Prepare the table and a tidy count file after the new-month seal."""

import csv
from pathlib import Path

import numpy as np

from . import month_cohort as env
from . import month_estimate as calc
from . import month_plan as check
from . import month_reader as run
from . import multi_model as m
from . import multi_plan as old
from .freeze import hashof, load

PAPER = Path("docs/paper/binding")
LABELS = {
    m.PRIMARY: "Same dates",
    m.MARGINAL: "Totals",
    old.PERMUTED: "Random dates",
    run.GRID: "Grid",
    run.DS: "DSNBF",
}
FIELDS = ("accuracy", "four", "stable", "all_sets", "flip", "invariant", "same_vote", "kept", "correct_kept")


def checked():
    data = load(run.OUT / "results.json")
    assert data["outputs"] == check.seal()
    packed = [load(check.batchfile(i)) for i in range(env.BATCHES)]
    assert data["scoring"] == [hashof(v) for v in packed]
    z = np.array([v["totals"] for v in packed])
    fresh = calc.compare(z)
    for a, b in zip(fresh["comparisons"], data["scores"]["comparisons"], strict=True):
        assert (a["method"], a["comparison"], a["endpoint"]) == (b["method"], b["comparison"], b["endpoint"])
        for field in ("point", "interval", "sd"):
            np.testing.assert_allclose(a[field], b[field], atol=1e-12)
    for k in ("overall", "separate"):
        assert fresh[k] == data["scores"][k]
    for row in fresh["overall"].values():
        denom = row["accuracy"]["den"]
        assert denom == env.BATCHES * int(np.prod(env.DIMS))
        assert row["all_sets"]["den"] * 4 == denom and (row["flip"]["den"] + row["invariant"]["den"]) * 2 == denom
        assert row["same_vote"]["den"] <= row["flip"]["den"]
        assert row["correct_kept"]["den"] == row["kept"]["num"]
    return data


def rate(x):
    return "--" if x is None else f"{100 * x:.2f}"


def band(v):
    a, b = v["interval"]
    z = v["point"]
    assert a <= z <= b
    return f"${100 * z:+.2f}~[{100 * a:.2f},\\,{100 * b:.2f}]$"


def table(scores):
    rows = scores["overall"]
    n = {k: int(a["den"]) for k, a in rows[m.PRIMARY].items()}
    comps = {(r["method"], r["comparison"], r["endpoint"]): r for r in scores["comparisons"]}
    assert set(comps) == set(calc.tests()) and set(rows) == set(LABELS)
    tex = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}",
        r"\toprule",
        r"& &\multicolumn{3}{c}{Four correct}&\multicolumn{3}{c}{Two correct}&\multicolumn{2}{c}{Selective}\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-10}",
        r"Reader & One & Change & Fixed & All & Change & Fixed & Shared & Kept & Correct\\",
        r"\midrule",
    ]
    for k in [run.DS, run.GRID, m.MARGINAL, old.PERMUTED, m.PRIMARY]:
        if k == m.MARGINAL:
            tex.append(r"\addlinespace[2pt]")
        name = LABELS[k]
        if k == m.PRIMARY:
            name = r"\textbf{" + name + "}"
        tex.append(" & ".join([name, *[rate(rows[k][v]["rate"]) for v in FIELDS]]) + r"\\")
    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}\par",
            r"\medskip",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrr@{}}\toprule",
            r"Difference (points) & One [95\% SI] & Four, change [95\% SI]\\",
            r"\midrule",
        ]
    )
    for a, b, _ in calc.tests()[:5]:
        tex.append(
            LABELS[a]
            + r" $-$ "
            + LABELS[b]
            + " & "
            + " & ".join(band(comps[a, b, q]) for q in ("accuracy", "four"))
            + r"\\"
        )
    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Two possible months per profile, with two sets of reports for each month. "
            r"One measures accuracy on all " + f"{n['accuracy']:,}" + r" decisions (\%). "
            r"The four-answer sets include "
            + f"{n['four']:,}"
            + r" with distinct answers by month (Change) and "
            + f"{n['stable']:,}"
            + r" with one common answer (Fixed). All also includes sets where reporting affects the answer. "
            r"The pairs hold the reporting seed fixed. Shared uses the "
            + f"{n['same_vote']:,}"
            + r" pairs where the five votes on this question are identical but the answers differ. "
            r"Kept is the fraction answered under the original rules. Correct is accuracy among them. "
            r"We report simultaneous intervals (SI) for the ten differences below.}",
            r"\label{tab:months}",
            r"\end{table*}",
        ]
    )
    return "\n".join(tex) + "\n"


def publish():
    study = checked()
    v = study["scores"]
    with (run.OUT / "counts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("fit", "model", "metric", "numerator", "denominator", "rate"))
        for name, r in [("all", v["overall"]), *v["separate"].items()]:
            for model in calc.READER:
                for key in FIELDS:
                    w.writerow([name, LABELS[model], key, *[r[model][key][n] for n in ("num", "den", "rate")]])
    (PAPER / "month-table.tex").write_text(table(v))
    print(hashof(study), study["unique"], v["critical"])


if __name__ == "__main__":
    publish()
