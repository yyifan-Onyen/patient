"""Projection audit with a deterministic extreme-case selection."""

import argparse
from pathlib import Path

import numpy as np

from . import correction_graph as cg
from . import cycle_reader as cr
from . import edge_limit as method
from . import edge_report as review
from . import freeze
from .assessment import identity

HERE = Path("docs/paper/binding")
RULE = dict(read="One", project="Project", bounded="Project (cap)", focus="Focus", focus_bounded="Focus (cap)")


def case():
    """Find the largest decision-level regression and check the displayed story."""
    selected = None
    path = cr.destination(4, "frozen", "test")
    for i, (f, logs) in enumerate(zip(cr.families("test"), freeze.load(path)["values"], strict=True)):
        p = cg.probabilities(logs)
        scores, _ = cg.adjusted(p)
        left, right = (cg.outcomes(scores[k], f.target)[:, 1:3] for k in ("read", "project"))
        diff = right - left
        index, side = np.unravel_index(diff.argmin(), diff.shape)
        if selected is None or diff[index, side] < selected[0]:
            selected = (diff[index, side], i, f, p, index, side)
    loss, i, f, p, index, side = selected
    assert (i, index, side, f.target) == (674, 1, 1, 0)
    assert f.relation == 2 and f.question.query == "you did the ___ second"
    assert "Elm stands for second." in f.question.history
    assert "Swap the meanings of pine and ash." in f.question.history
    proposed, u, v = [(i, a, b) for i in range(3) for a, b, t in cg.edges(i) if t == f.target][index]
    histories = cr.variants(f.question)
    left, right = (cr.QUOTED.findall(histories[j].history) for j in (u, v))
    assert proposed == 1 and left == ["folding", "packing", "laundry"] and right == ["packing", "folding", "laundry"]
    all_rows, ceiling = method.all_edges(p)
    results = {k: cg.outcomes(y, f.target)[index] for k, y in all_rows.items()}
    assert np.isclose(results["project"][2] - results["read"][2], loss)
    assert np.isclose(results["focus"][0] - results["read"][0], ceiling[f.target][index])
    assert [round(x * 100, 2) for x in results["read"][3:5]] == [7.02, 99.11]
    return results


def plot(result):
    raw, project, focus = [result[k] for k in ("read", "project", "focus")]

    def convert(x, y):
        return f"({x * 5.02:.4f},{y * 4.25:.4f})"

    points = {k: convert(y[1], y[2]) for k, y in result.items()}
    z = raw[1] * raw[2]
    assert project[1] * project[2] > z and focus[1] * focus[2] > z
    curve = " ".join(convert(x, z / x) for x in np.geomspace(z, 1, 100))
    lines = [r"\draw[ink!70,dash pattern=on 2.4pt off 1.9pt,line width=.85pt] plot coordinates {" + curve + "};"]
    for name in ("read", "focus", "project"):
        lines.append(r"\coordinate (" + name + ") at " + points[name] + ";")
    (HERE / "edge-curve.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for j, k in enumerate(method.METHODS):
        y = 2.72 - j * 0.56
        row = result[k]
        color = {"project": "ochre!80!black", "focus": "teal!88!black"}.get(k, "ink")
        lines.append(r"\node[anchor=west,inner sep=0pt,text=" + color + "] at (0," + f"{y:.3f}" + "){" + RULE[k] + "};")
        for x, a, w in zip((4.46, 6.54, 8.50), (1, 2, 0), (2, 2, 3), strict=True):
            lines.append(
                r"\node[anchor=east,inner sep=0pt,text="
                + color
                + f"] at ({x:.2f},{y:.3f})"
                + "{"
                + f"{100 * row[a]:.{w}f}"
                + r"\%};"
            )
    (HERE / "edge-rows.tex").write_text("\n".join(lines) + "\n")


def aggregate(sizes):
    digest = review.register()
    lines = [
        r"""\begin{table*}[t]\centering\small
\setlength{\tabcolsep}{2.7pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrlrrrrr@{}}\toprule
Size & Reader & Ceiling & Rule & Joint $\Delta$ & 95\% interval & Corr.\ $\Delta$ & Worst & Drops\\\midrule"""
    ]
    for b in sizes:
        for a in cr.READERS:
            name = cr.label(b, a)
            x = freeze.load(review.ROOT / "test" / f"{name}.json")
            assert x["design"] == digest and x["parent"] == identity(str(cr.destination(b, a, "test")))
            if len(lines) > 1:
                lines.append(r"\addlinespace[2pt]")
            for i, k in enumerate(method.METHODS[1:]):
                v = x["data"][k]
                d = v["joint"]
                ceiling = x["limits"]["delta"]
                row = [
                    f"{b}B" if not i and a == "frozen" else "",
                    "Frozen" if not i and a == "frozen" else "Vanilla" if not i else "",
                    f"{100 * ceiling:.4f}" if not i else "",
                    RULE[k],
                    f"{100 * d['delta']:+.4f}",
                    f"[{100 * d['lo']:+.4f}, {100 * d['hi']:+.4f}]",
                    f"{100 * v['correction']['delta']:+.4f}",
                    f"{100 * v['worst']:.2f}",
                    f"{v['loss_gt_1pt']:,}",
                ]
                lines.append(" & ".join(row) + r"\\")
    lines.extend(
        [
            r"""\bottomrule\end{tabular*}
\caption{Fixed agreement, three entries. Changes from One in percentage points. Ceiling averages
the sharp bounds for individual pairs, which may require incompatible policies.
Worst is the largest reduction in a specific correction. Drops counts reductions
exceeding one point out of 11,520 corrections. Intervals resample the 240 source cards.
The 4B projection results motivated the follow-up rules.}
\label{tab:limits}
\end{table*}"""
        ]
    )
    (HERE / "edge-bounds.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", choices=cr.SIZES, default=cr.SIZES)
    opts = p.parse_args()
    plot(case())
    aggregate(opts.sizes)
