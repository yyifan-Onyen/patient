"""Publication graphic and independent check of matched coverage results."""

from pathlib import Path

import numpy as np

from . import multi_quota as q
from .freeze import hashof, load

PAPER = Path("docs/paper/binding")
PRIMARY = "linked"
CONTROLS = [
    ("linked", "totals", "Dates vs. Totals"),
    ("linked", "mean-shuffled", "Dates vs. Random"),
    ("linked", "DSNBF-direct", "Dates vs. D (C)"),
    ("linked", "DSNBF-extracted", "Dates vs. D (E)"),
    ("answer-grid-direct", "DSNBF-direct", "Grid vs. D (C)"),
    ("answer-grid-extracted", "DSNBF-extracted", "Grid vs. D (E)"),
]


def inspect():
    r = load(q.BASE / "curves.json")
    assert r["plan"] == q.register()
    assert q.N == 120
    intervals = r["intervals"]["values"]
    assert len(intervals) == 42
    assert set((a, b) for a, b, _ in CONTROLS) == set(q.CONTROLS)
    for kind, curves in r["score"].items():
        inputs = q.ready(kind)
        for reader, (z, hit) in inputs.items():
            # Independent computation without bootstrap multiplicities.
            ordered = []
            for row, truth in zip(z, hit, strict=True):
                _, inv = np.unique(-row, return_inverse=True)
                n = np.bincount(inv)
                successes = np.bincount(inv, weights=truth)
                ordered.append(np.repeat(successes / n, n))
            check = np.cumsum(np.mean(ordered, axis=0)) / np.arange(1, q.N + 1)
            np.testing.assert_allclose(curves[reader], np.r_[check, check.mean()], rtol=1.0e-11, atol=1.0e-12)
    for item in intervals:
        k = item["coverage"]
        j = k - 1 if k != "mean" else -1
        point = item["estimate"]
        s = r["score"]["margin"]
        assert np.isclose(point, s[item["a"]][j] - s[item["b"]][j])
        assert item["si"][0] <= point <= item["si"][1]
    return r


def bounds(a):
    from fractions import Fraction as Q

    from . import multi_frontier as oracle
    from .assessment import identity

    key = "11797d02cc36e9cef3dcc0ed5aed6008ac28ef0394d330a85e7dd5869a4f77e4"
    r = load(q.BASE / "oracle" / (key + ".json"))
    assert hashof(r) == key and r["implementation"] == identity(oracle.__file__)
    assert hashof(a) == r["curves"] == oracle.CURVE
    for route, pairs, n, above in (("direct", 23702, 7302, 120), ("extracted", 27623, 7247, 109)):
        v = r["stats"][route]
        assert pairs == v["pairs"] and n == v["winners"]
        top = np.asarray(v["accuracy"])
        assert np.all(np.diff(top) < 1.0e-12)
        assert abs(top[-1] - n / 8640) < 1.0e-12
        assert int((np.array(a["score"]["margin"]["linked"][:-1]) > top + 1e-10).sum()) == above
        for name in ["independent", "cached"]:
            raw = sum(Q(h[name]) * h["groups"] for h in v["counts"])
            assert raw == Q(v[name]) * pairs
    return r["stats"]["direct"]["accuracy"]


def draw(a):
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=.983cm,y=1cm,line cap=round,line join=round,text=ink,font=\sffamily\footnotesize]",
    ]

    def text(x, y, value, anch="west", color="ink", extra=""):
        lines.append(
            rf"\node[inner sep=0pt,text={color},anchor={anch}{extra}] at ({x:.4f},{y:.4f})" + "{" + value + "};"
        )

    def draw_line(x, y, x2, y2, opt="ink,thin"):
        lines.append(rf"\draw[{opt}] ({x:.4f},{y:.4f}) -- ({x2:.4f},{y2:.4f});")

    def point(x, y, col, square=False):
        if square:
            lines.append(rf"\fill[{col}] ({x - 0.048:.4f},{y - 0.048:.4f}) rectangle ++(.096,.096);")
        else:
            lines.append(rf"\fill[{col}] ({x:.4f},{y:.4f}) circle[radius=.053cm];")

    for x, value in [(0.0, "A   Accuracy on retained questions"), (7.88, r"B   Differences at 80\% coverage")]:
        text(x, 5.17, value, extra=r",font=\sffamily\small\bfseries")
    draw_line(0, 4.88, 7.35, 4.88)
    draw_line(7.88, 4.88, 15.95, 4.88)

    def px(k):
        return 0.89 + 6.17 * k / q.N

    def py(val):
        return 0.71 + 3.36 * (val - 0.8) / 0.2

    for u in (80, 85, 90, 95, 100):
        y = py(u / 100)
        text(0.72, y, str(u) + r"\%", "east")
        draw_line(0.89, y, px(q.N), y, "ink!17,thin")
    for k in (0, 30, 60, 90, 120):
        text(px(k), 0.44, str(round(100 * k / q.N)) + r"\%", "center")
    text(3.94, -0.03, r"Coverage per question", "center")
    draw_line(0.89, 0.71, px(q.N), 0.71)
    draw_line(px(96), 0.71, px(96), py(1.0), "ink!48,thin")
    tags = [
        ("bound", "Row limit", 5.33, "ink", "densely dotted,line width=.8pt"),
        ("mean-shuffled", "Random dates", 2.32, "ochre!92!black", "dashed,line width=.72pt"),
        ("linked", "Same dates", 0, "teal", "solid,line width=1.05pt"),
    ]
    for k, label, x, col, style in tags:
        draw_line(x, 4.55, x + 0.34, 4.55, col + "," + style)
        text(x + 0.44, 4.55, label, color=col)
        v = bounds(a) if k == "bound" else a["score"]["margin"][k][: q.N]
        assert min(v) > 0.80 and max(v) <= 1.0
        coords = " ".join(f"({px(j + 1):.4f},{py(p):.4f})" for j, p in enumerate(v))
        lines.append(rf"\draw[{col},{style}] plot coordinates " + "{" + coords + "};")
        point(px(96), py(v[95]), col)

    def right(x):
        return 11.5 + 0.387 * x

    for x in (0, 4, 8):
        draw_line(right(x), 0.71, right(x), 4.27, "ink!55,thin" if x == 0 else "ink!19,thin")
        text(right(x), 0.44, str(x), "center")
    text(12.91, -0.03, "Percentage points", "center")
    text(7.88, 4.57, "Comparison")
    text(15.92, 4.57, "Gap", "east")
    for j, (m, n, name) in enumerate(CONTROLS):
        y = 4.02 - 0.495 * j - (0.17 if j >= 2 else 0) - (0.17 if j >= 4 else 0)
        (item,) = [w for w in a["intervals"]["values"] if w["a"] == m and w["b"] == n and w["coverage"] == 96]
        lo, hi = [100 * p for p in item["si"]]
        gap = item["estimate"] * 100
        text(7.88, y, name)
        col = "teal" if j < 2 else "ochre!88!black" if j < 4 else "ink"
        draw_line(right(lo), y, right(hi), y, col + ",line width=.9pt")
        for x in (lo, hi):
            draw_line(right(x), y - 0.046, right(x), y + 0.046, col + ",thin")
        point(right(gap), y, col, square=j >= 4)
        text(15.92, y, f"{gap:+.2f}", "east", color=col)
        if j in (1, 3):
            draw_line(7.88, y - 0.336, 15.92, y - 0.336, "ink!20,thin")
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"""\caption{Post hoc comparison at equal answer rates. Readers rank cases by the gap between the two
largest probabilities. (A) We average over 72 lists. The vertical line marks 96 of 120 people.
Row limit is the highest expected score using only the five computed votes for that question,
even allowing a lookup fitted on test labels (Appendix~\ref{sec:rowlimit}).
(B) D denotes DSNBF on computed (C) or extracted (E) votes. Same dates and Random dates are
abbreviated to Dates and Random. Grid and DSNBF have the same votes. Dates uses the full diary.
Bars are simultaneous 95\% intervals over 42 differences.}
\label{fig:quota}\end{figure*}""",
        ]
    )
    (PAPER / "public-quota.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    obj = inspect()
    draw(obj)
    print(hashof(obj))
