"""Build position-control tables directly from the signed score records."""

import argparse
from pathlib import Path
from statistics import mean

from . import erased, locate, locate_results, site_result
from .freeze import identity, load

PAPER = Path("docs/paper/binding")
NAMES = {"main": "Notes", "paraphrase": "Reworded", "dialogue": "Dialogue", "prose": "Prose"}


def pct(v):
    return f"{100 * v:.2f}"


def statement(z):
    assert abs(z["same"] - z["coherent_error"] - z["joint"]) < 1.0e-9
    assert abs(z["hit"] - z["one"] / 2 - z["joint"]) < 1.0e-9
    assert z["joint"] <= z["same"] - z["same_wrong_word"] + 1.0e-9
    return [pct(z[k]) for k in ("same", "joint")]


def summarize(part):
    rows = []
    phase = "Development" if part == "dev" else "Held-out"
    reg = site_result.registered()
    for c, name in NAMES.items():
        current = [name]
        check = []
        for b in locate.SIZES:
            data = load(site_result.destination(part, b, c))
            assert data["registration"] == reg and data["size"] == b and data["part"] == part and data["condition"] == c
            trial = {
                model: {m: mean(scores) for m, scores in fields.items()} for model, fields in data["results"].items()
            }
            first = [trial[k]["joint"] for k in ("first", "last")]
            if b == 4:
                check = first
                current.extend(map(pct, first))
            assert check == first
            for k in ("rank", "pattern", "surface"):
                if k == "surface":
                    current.extend(statement(trial[k]))
                else:
                    assert trial[k]["same"] == 1
                    current.append(pct(trial[k]["joint"]))
        rows.append(" & ".join(current) + r"\\")
    table = (
        r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}\toprule
&\multicolumn{2}{c}{Fixed}&\multicolumn{4}{c}{4B survey}&\multicolumn{4}{c}{8B survey}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-11}
Input & First & Last & Rank & Pattern & Same & Surface & Rank & Pattern & Same & Surface\\\midrule
"""
        + "\n".join(rows)
        + rf"""
\bottomrule\end{{tabular*}}
\caption{{{phase} position controls. First and Last always select one end of the eligible list.
Rank, Pattern and Surface use progressively more information. Entries give joint success (\%),
except Same, the percent of episodes where Surface selects the same position in both histories.
The other four predictors always do. Each fitted model uses rewards from the indicated survey and
no model call at evaluation. We average three trials.}}
\label{{tab:location-controls}}\end{{table*}}"""
    )
    (PAPER / "location-controls.tex").write_text(table + "\n")


def comparisons(part):
    phase = "Development" if part == "dev" else "Held-out"
    rows = []
    lock = locate.locked(), erased.locked()
    for b in locate.SIZES:
        if rows:
            rows.append(r"\addlinespace[3pt]")
        for c, name in NAMES.items():
            raw = load(locate_results.destination(b, part, c))
            meta = raw["meta"]
            assert (meta["visible"], meta["masked"]) == lock and meta["evaluator"] == identity(locate_results.__file__)
            assert meta["size"] == b and meta["part"] == part and meta["condition"] == c
            z = raw["scores"]
            values = [str(b) + "B" if c == "main" else "", name]
            assert all(z[k]["same"] == 1 for k in ("erased", "erased-forward", "erased-reverse"))
            values.extend(pct(z[k]["joint"]) for k in ("inline+", "inline-", "inline", "list+", "list-", "list"))
            values.extend(statement(z["both"]))
            values.extend([pct(z["erased"]["joint"])])
            rows.append(" & ".join(values) + r"\\")
            print(part, b, c, *values[2:], sum(v["tokens"] for v in raw["cost"].values()))
    table = (
        r"""\begin{table*}[t]\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}\toprule
&&\multicolumn{3}{c}{Inline}&\multicolumn{3}{c}{List}&\multicolumn{2}{c}{All four}&Erased\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}
Size & Input & Fwd & Rev & Both & Fwd & Rev & Both & Same & Joint & Joint\\\midrule
"""
        + "\n".join(rows)
        + rf"""
\bottomrule\end{{tabular*}}
\caption{{{phase} frozen position readers (\%). Each display uses forward and reversed code
assignments. Both sums code logits after matching positions. All four combines the two displays.
Same gives the fraction that point to the same position. All other entries give joint success. An
additional reader sees the word list and positions without their correspondence. Its positions
agree by construction.}}
\label{{tab:location-model}}\end{{table*}}"""
    )
    (PAPER / "location-model.tex").write_text(table + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("dev", "test"))
    ap.add_argument("--neural", action="store_true")
    a = ap.parse_args()
    summarize(a.part)
    if a.neural:
        comparisons(a.part)
