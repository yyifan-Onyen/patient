"""Make a two-panel decision chart and all 20 primary differences."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dual_score as trial
from . import dual_verify as audit
from .freeze import hashof, load

PAPER = Path("docs/paper/binding")


def interval(rec):
    y, a, b = rec
    assert a is not None and a < y < b
    return rf"$ {y:+.2f}\ [ {a:+.2f},\,{b:+.2f}]$"


def table(z):
    lines = [
        r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{1.8pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}
\toprule
 & & \multicolumn{3}{c}{Price compared with the marginal mode}\\
\cmidrule(lr){3-5}
Exchange & Input & Changed & Unchanged & All\\
\midrule"""
    ]
    rows = z["intervals"]["main"]
    for kind, keys in enumerate([["changed", "kept", "all"], ["weighted", "weighted"]]):
        if kind:
            lines.append(r"""\midrule
 & & \multicolumn{3}{c}{Sixfold weighted score}\\
\cmidrule(lr){3-5}
Exchange & Input & Price vs.\ Mode & Price vs.\ cap & Price score (\%)\\
\midrule""")
        for i, design in enumerate(z["axes"][0]):
            for j, view in enumerate(z["axes"][1]):
                title = ["All neighbors", "One neighbor"][i] if not j else ""
                out = [title, ["Reports", "With calendar"][j]]
                for pos, key in enumerate(keys):
                    alt = "Local cap" if kind and pos == 1 else "Mode"
                    mark = "/".join((design, view, "Price", alt, key))
                    out.append(interval(rows[mark]))
                if kind:
                    out.append(f"{z['values'][i][j][1][4]:.2f}")
                lines.append(" & ".join(out) + r" \\")
    lines.append(r"""\bottomrule
\end{tabular*}
\caption{A fresh simulation with 23,040 people. Each of the 23,009 eligible people contributes
equally to the pair analysis. All neighbors averages over every admissible exchange on the graph.
One neighbor pairs the original schedule with one randomly selected neighbor.
The cap limits the predicted cost of an edit separately for each person and question.
Differences in percentage points with simultaneous 95\% intervals across the 20 comparisons.
All gives each pair equal weight within a person, irrespective of the answer.}
\label{tab:price}
\end{table*}""")
    return "\n".join(lines) + "\n"


def chart(z):
    lines = [
        r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}[x=1cm,y=1cm,font=\small,text=ink,
tag/.style={inner sep=1.1pt,fill=white,fill opacity=.92,text opacity=1,rounded corners=.5pt},
grid/.style={ink!15,line width=.25pt}]
\node[rotate=90] at (-.82,2.47) {Gain on changed answers (points)};"""
    ]
    val = np.array(z["values"])[0]
    panel_width = 6.61
    high = 4.94
    den = np.array(z["counts"])[0].sum(0)
    ratio = den[1] / den[2]
    for j, (tx, ty) in enumerate(
        [([-2, 0, 2, 4, 6, 8], [-5, 0, 5, 10, 15]), ([-1, 0, 1, 2, 3, 4], [-2, 0, 2, 4, 6, 8])]
    ):
        shift = [0, 7.51][j]
        lines.append(rf"\begin{{scope}}[xshift={shift}cm]")
        title = ["A   Reports only", "B   Reports and calendar"][j]
        lines.append(rf"\node[anchor=west,font=\small\bfseries,inner sep=0pt] at (0,5.26) {{{title}}};")
        x0, x1, y0, y1 = [(-2.6, 9.3, -6.7, 17.25), (-1.12, 4.48, -2.25, 8.35)][j]

        def point(x, y, dx=0, dy=0, limits=(x0, x1, y0, y1)):
            a, b, c, d = limits
            return f"({panel_width * (x - a) / (b - a) + dx:.4f},{high * (y - c) / (d - c) + dy:.4f})"

        def seg(a, b, style, point=point, lines=lines):
            lines.append(rf"\draw[{style}] {point(*a)} -- {point(*b)};")

        lines.append(
            rf"\fill[teal!7] {point(0, 0)} -- {point(y1 / ratio, y1)} -- {point(x1, y1)}"
            rf" -- {point(x1, ratio * x1 / 6)} -- cycle;"
        )
        for x in tx:
            seg((x, y0), (x, y1), "grid" if x else "ink!50,thin")
            lines.append(rf"\node[anchor=north,font=\footnotesize,inner sep=1.8pt] at {point(x, y0)} {{{x}}};")
        for y in ty:
            seg((x0, y), (x1, y), "grid" if y else "ink!50,thin")
            lines.append(rf"\node[anchor=east,font=\footnotesize,inner sep=1.8pt] at {point(x0, y)} {{{y}}};")
        seg((0, 0), (x1, x1 * ratio / 6), "teal!70!ink,dashed,thin")
        seg((0, 0), (y1 / ratio, y1), "teal!70!ink,dashed,thin")
        # Styles, label coordinates in cm and alignments avoid overlap between near points.
        locations = [
            {
                "Mode": (0.16, 1.85, "west"),
                "Price": (1.62, 2.82, "east"),
                "Product": (6.42, 2.67, "east"),
                "Raw": (0.62, 0.22, "west"),
                "Joint six": (4.25, 4.09, "east"),
                "Bounded six": (5.82, 4.56, "east"),
            },
            {
                "Mode": (0.14, 1.6, "west"),
                "Price": (2.39, 3.10, "east"),
                "Product": (5.82, 2.39, "east"),
                "Raw": (1.15, 0.44, "west"),
                "Joint six": (4.23, 4.13, "east"),
                "Bounded six": (5.46, 4.48, "east"),
            },
        ][j]
        names = {
            "Mode": "Mode",
            "Price": "Price",
            "Product": "Product",
            "Raw": "Equal",
            "Joint six": "Greedy, $w=6$",
            "Bounded six": "Search, $w=6$",
        }
        base = val[j, 0]
        labels = []
        dots = []
        for key, (a, b, anchor) in locations.items():
            scores = val[j, z["axes"][2].index(key)] - base
            x, y = -scores[1], scores[2]
            assert x0 < x < x1 and y0 < y < y1 and a < panel_width and b < high
            color = {"Price": "teal!80!black", "Product": "ochre!80!black", "Bounded six": "ochre!80!black"}.get(
                key, "ink"
            )
            if key == "Price":
                fmt = r"font=\small\bfseries"
                mark = (
                    rf"\filldraw[draw=white,fill={color},line width=.5pt] {point(x, y, 0, 0.119)} -- "
                    rf"{point(x, y, 0.119, 0)} -- {point(x, y, 0, -0.119)} -- {point(x, y, -0.119, 0)} -- cycle;"
                )
            else:
                fmt = r"font=\footnotesize"
                fill = "white" if key == "Product" else color
                mark = rf"\filldraw[draw={color},fill={fill},line width=.75pt] {point(x, y)} circle (.062);"
            lines.append(rf"\draw[{color}!72,line width=.35pt] {point(x, y)} -- ({a},{b});")
            labels.append(rf"\node[tag,{fmt},anchor={anchor},text={color}] at ({a},{b}) {{{names[key]}}};")
            dots.append(mark)
        lines += labels + dots
        lines.append(r"\end{scope}")
    lines.append(r"""\node at (7.06,-.62) {Loss on unchanged answers (points)};
\end{tikzpicture}
\caption{Which trade is worth making? Each point compares an answer policy to Mode.
The shaded region improves the sixfold weighted score while reducing ordinary pair accuracy.
The dashed boundaries denote zero gain under the two weightings. The diamond is the policy
fixed for the second test. Product treats answers as independent. Equal optimizes the
unweighted score. The panels use different scales. See Table~\ref{tab:price} for intervals.}
\label{fig:prices}
\end{figure*}""")
    return "\n".join(lines) + "\n"


def main(publish):
    z = load(trial.FINAL)
    assert hashof(z) == audit.PREVIOUS
    manifest = load(audit.OUT / "summary.json")
    assert manifest["result"] == hashof(z) and manifest["pass_count"] == 16
    docs = {"price-table": table(z), "price-chart": chart(z)}
    for k, t in docs.items():
        if publish:
            (PAPER / (k + ".tex")).write_text(t)
        print(k, hashof(t))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("check", "publish"))
    main(p.parse_args().mode == "publish")
