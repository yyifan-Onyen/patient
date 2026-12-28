"""A common zero and scale for empirical differences under shared fallback."""

import argparse
from math import ceil
from pathlib import Path
from statistics import mean

from .freeze import load
from .repair_study import CASES, COMPARISONS, ROOT, TRIALS, verify

PAPER = Path("docs/paper/binding")
NAMES = ("Notes", "Reworded", "Dialogue", "Free text")
PAIRS = (r"Linked $-$ shuffled", r"Linked $-$ vanilla", r"Vanilla $-$ uniform")


def data(split):
    spec = verify()
    rows = []
    sizes = []
    review = []
    for b in (4, 8):
        versions = list((ROOT / split / str(b)).glob("main-*.json"))
        seeds = load(max(versions))["trials"]
        assert seeds == list(TRIALS) or (split == "dev" and seeds == [27])
        sizes.append(len(seeds))
        for c, title in zip(CASES, NAMES, strict=True):
            if c != "main" and split == "dev":
                continue
            z = load(ROOT / split / str(b) / f"{c}-{len(seeds)}.json")
            assert z["spec"] == spec and z["trials"] == seeds
            q = z["methods"]
            for (a, alt), pair in zip(COMPARISONS, PAIRS, strict=True):
                v = z["effects"][a + "-" + alt]["average"]
                for m in ["strict", "plain", "transposed"]:
                    d = mean(q[f"{a}-{t}"][m]["joint"] - q[f"{alt}-{t}"][m]["joint"] for t in seeds)
                    assert abs(d - v[m]) < 1e-12
                if c == "main" or (a == "paired" and alt == "shuffle"):
                    rows.append((b, title, pair, v))
            if c == "main":
                for m in ("plain", "transposed"):
                    for arm in ("paired", "shuffle", "uniform", "vanilla"):
                        changes = {
                            k: mean(q[f"{arm}-{t}"][m][k] - q[f"{arm}-{t}"]["strict"][k] for t in seeds)
                            for k in ("joint", "misreject", "outside")
                        }
                        review.append(dict(size=b, arm=arm, backup=m, seeds=len(seeds), **changes))
    return rows, sizes, review


def num(d):
    return "0.00" if abs(d) < 0.00005 else f"{100 * d:+.2f}"


def figure(split, rows, sizes):
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]
    h = 0.415
    top = h * len(rows)
    left, right = 5.20, 9.72
    lo = min(-10, -10 * ceil(-min(r[-1]["random_low"] for r in rows) * 10))
    hi = max(10, 10 * ceil(max(r[-1]["random_high"] for r in rows) * 10))

    def at(percent):
        return left + (percent - lo) / (hi - lo) * (right - left)

    def label(x, y, text, style="", anchor="center"):
        lines.append(rf"\node[anchor={anchor},inner sep=0pt,{style}] at ({x:.4f},{y:.4f}) {{{text}}};")

    def segment(x, y, v, w, style):
        lines.append(rf"\draw[{style}] ({x:.4f},{y:.4f})--({v:.4f},{w:.4f});")

    header = top + 0.51
    bold = r"font=\sffamily\bfseries\footnotesize"
    for x, name in ((0, "Size"), (0.86, "Input"), (2.37, "Difference")):
        label(x, header, name, bold, "west")
    label((left + right) / 2, header + 0.1, "Shared fallback range", bold)
    metrics = [("strict", "Strict", 10.88), ("plain", "First", 12.05), ("transposed", "Swap", 13.22)]
    for _, name, z in metrics:
        label(z, header, name, bold, "east")
    label(15.82, header, "Possible range", bold, "east")
    for t in [lo, 0, hi]:
        z = at(t)
        label(z, top + 0.26, "$" + format(t, "+d") + "$" if t else "$0$", r"font=\sffamily\scriptsize")
        segment(z, top + 0.05, z, -0.02, "ink!44,line width=.45pt" if not t else "ink!17,line width=.32pt")
    for j, (b, kind, what, d) in enumerate(rows):
        y = top - h * (j + 0.5)
        if not j or rows[j - 1][0] != b:
            label(0.02, y, f"{b}B", bold, "west")
            if j:
                segment(0, y + h / 2, 15.85, y + h / 2, "ink!42,line width=.50pt")
        if not j or rows[j - 1][:2] != (b, kind):
            label(0.86, y, kind, "", "west")
        label(2.37, y, what, "", "west")
        a, c = at(100 * d["random_low"]), at(100 * d["random_high"])
        segment(a, y, c, y, "teal!53,line width=3.1pt")
        for z in (a, c):
            segment(z, y - 0.064, z, y + 0.064, "teal!88!black,line width=.8pt")
        strict = at(100 * d["strict"])
        style = "fill=ochre,draw=white,line width=.42pt"
        lines.append(rf"\filldraw[{style}] ({strict:.4f},{y:.4f}) circle (2.1pt);")
        for key, _, x in metrics:
            label(x, y, "$" + num(d[key]) + "$", "", "east")
        lbl = r"$[" + num(d["random_low"]) + r",\, " + num(d["random_high"]) + "]$"
        label(15.82, y, lbl, r"font=\footnotesize\color{teal!70!black}", "east")
    suffix = "Three seeds at both sizes." if sizes == [3, 3] else "Three 4B seeds and the first 8B seed."
    part = "development" if split == "dev" else "held-out"
    lines.extend(
        [
            r"\end{tikzpicture}",
            rf"""\caption{{Recall, {part} episodes, percentage points. {suffix}
The dot is the strict joint success difference. The bar spans all possible differences if both policies use
one common randomized reader on invalid replies. First and Swap use the frozen reader before and after
interchanging its two proposed words. The range describes changes to the reading policy, with the
observed samples fixed. It does not give a confidence interval.}}
\label{{fig:common}}\end{{figure*}}""",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=("dev", "test"))
    args = cli.parse_args()
    rows, sizes, risks = data(args.split)
    (PAPER / "common-figure.tex").write_text(figure(args.split, rows, sizes))
    print(len(rows), sizes)
    print(max(risks, key=lambda z: z["misreject"]))
