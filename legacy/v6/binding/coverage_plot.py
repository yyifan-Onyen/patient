"""Concentration and finite-population estimates in one scalable figure."""

import json
from math import log2

from .plots import PAPER
from .support_map import ROOT


def build():
    data = {b: json.loads((ROOT / f"{b}.json").read_bytes())["tables"]["correct"] for b in (4, 8)}
    out = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round,line join=round]",
        r"\definecolor{slate}{HTML}{486998}",
    ]

    def add(s):
        out.append(s)

    def point(x, y):
        return "(" + f"{x:.4f},{y:.4f}" + ")"

    def line(x, y, u, v, options):
        add(r"\draw[" + options + "] " + point(x, y) + " -- " + point(u, v) + ";")

    def label(x, y, s, options=""):
        add(r"\node[inner sep=0.7pt," + options + "] at " + point(x, y) + "{" + s + "};")

    def curve(xys, options):
        add(r"\draw[" + options + "] plot coordinates {" + " ".join(point(x, y) for x, y in xys) + "};")

    y0 = 0.44
    h = 2.73
    w = 4.39
    origins = (0.91, 6.17, 11.35)
    heading = r"anchor=west,font=\sffamily\bfseries\footnotesize"
    for index, (left, title) in enumerate(
        zip(origins, ("Share of all corrections", "Mixed groups at 4B", "Mixed groups at 8B"), strict=True)
    ):
        label(left, 3.69, title, heading)
        for k in (0, 25, 50, 75, 100):
            y = y0 + h * k / 100
            line(left, y, left + w, y, "ink!19,line width=.36pt")
            if index == 0:
                label(left - 0.06, y, str(k) + r"\%", r"anchor=east,font=\sffamily\scriptsize")
        if index == 0:
            xs = [1, 4, 16, 64, 256, 512]
            for x in xs:
                label(left + w * log2(x) / 9, y0 - 0.24, str(x), r"font=\sffamily\scriptsize")
            label(left + w / 2, y0 - 0.63, "Prompts in descending order")
            for b, c, pattern in [(4, "teal", "solid"), (8, "slate", "densely dashed")]:
                table = data[b]["strict"]
                hist = table["histogram"]
                ranked = sorted([int(s) for s, count in hist.items() for _ in range(count)], reverse=True)
                assert len(ranked) == 512
                assert sum(ranked) == table["count"]
                points = []
                cumulative = 0
                for k, v in enumerate(ranked, 1):
                    cumulative += v
                    if v == 0 and k != 512:
                        continue
                    x = left + log2(k) / 9 * w
                    y = y0 + cumulative / table["count"] * h
                    points.append((x, y))
                    if k == 10:
                        add(r"\fill[" + c + "] " + point(x, y) + " circle[radius=.054];")
                        label(
                            x - 0.13,
                            y + (0.05 if b == 4 else 0.23),
                            f"{100 * table['top10']:.1f}" + r"\%",
                            r"anchor=east,fill=white,text=" + c,
                        )
                curve(points, c + ",line width=1.15pt," + pattern)
            label(left + 2.22, y0 + h * 0.67, "4B", r"text=teal,font=\sffamily\bfseries\footnotesize")
            label(left + 3.67, y0 + h * 0.43, "8B", r"text=slate,font=\sffamily\bfseries\footnotesize")
        else:
            b = 4 * index
            table = data[b]["train"]["curves"]
            samples = (2, 4, 8, 16, 32, 64, 96)
            coords = [left + w * (log2(k) - 1) / (log2(96) - 1) for k in samples]
            for x, k in zip(coords, samples, strict=True):
                label(x, y0 - 0.24, str(k), r"font=\sffamily\scriptsize" + (r"\bfseries" if k == 8 else ""))
            label(left + w / 2, y0 - 0.63, "Replies per group")
            upper = [(x, y0 + h * table[str(k)]["upper"]) for x, k in zip(coords, samples, strict=True)]
            lower = [(x, y0 + h * table[str(k)]["lower"]) for x, k in zip(coords, samples, strict=True)]
            add(r"\fill[teal!17] " + " -- ".join(point(*p) for p in upper + lower[::-1]) + " -- cycle;")
            line(coords[2], y0, coords[2], y0 + h * (0.56 if b == 4 else 1.0), "ink!40,line width=.43pt,densely dotted")
            for measure, c, pattern in (
                ("shuffled", "ochre!91!black", "densely dashed"),
                ("mixed", "teal!93!black", "solid"),
            ):
                pairs = [(x, y0 + h * table[str(k)][measure]) for x, k in zip(coords, samples, strict=True)]
                curve(pairs, c + ",line width=1.12pt," + pattern)
                for j, (x, y) in enumerate(pairs):
                    add(r"\fill[" + c + "] " + point(x, y) + " circle[radius=" + (".057" if j == 2 else ".033") + "];")
            for field, _name, dy in [("shuffled", "Pooled", 0.21), ("mixed", "Within", -0.25)]:
                if b == 4 and field == "mixed":
                    x, y = coords[2] + 0.41, y0 + 0.27
                    side = "west"
                elif b == 4:
                    x, y = coords[2] - 0.03, y0 + h * table["8"][field] + 0.45
                    side = "east"
                else:
                    x, y = coords[2] - 0.07, y0 + h * table["8"][field] + dy
                    side = "east" if field == "shuffled" else "west"
                c = "ochre!90!black" if field == "shuffled" else "teal!90!black"
                label(x, y, f"{100 * table['8'][field]:.1f}" + r"\%", "anchor=" + side + ",fill=white,text=" + c)
            if b == 4:
                for j, (title, c, pattern) in enumerate(
                    [("Pooled", "ochre!92!black", "densely dashed"), ("Within prompt", "teal", "solid")]
                ):
                    y = y0 + h - 0.26 - 0.4 * j
                    line(left + 0.03, y, left + 0.59, y, c + ",line width=1.10pt," + pattern)
                    label(left + 0.71, y, title, r"anchor=west")
    out.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{Successful corrections concentrate on a few prompts before learning. "
            r"Left, cumulative share of successful corrections as we add prompts from most to least productive. "
            r"Dots mark the top ten of 512 prompts. Center and right, chance of both reward values. "
            r"Pooling the replies to all false statements (dashed) overstates the chance within a prompt (solid). "
            r"Labels show the training group size of eight. Bands are 95\% source bootstrap intervals. "
            r"All horizontal scales are logarithmic.}",
            r"\label{fig:support}",
            r"\end{figure*}",
        ]
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (PAPER / "coverage.tex").write_text(build())
