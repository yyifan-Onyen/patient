"""How much of a gain is due to nominating the right alternative?"""

import argparse
from collections import defaultdict
from math import ceil
from statistics import mean

from .diagnostics import infer
from .freeze import load
from .plots import PAPER
from .realign import ROOT

VIEWS = (("main", "Notes"), ("paraphrase", "Reworded"), ("prose", "Accounts"), ("dialogue", "Dialogue"))
METHODS = (
    ("frozen/recall", "Frozen"),
    ("recall/vanilla", "Vanilla"),
    ("recall/paired", "Paired"),
    ("recall/shuffle", "Shuffled"),
)
FACTORS = ("default", "own", "statement")


def decompose(d):
    bucket = defaultdict(list)
    for m in d["records"]:
        for z in m["groups"]:
            bucket[z["source"]].append(z)
    effects = defaultdict(list)
    for _sid, recs in sorted(bucket.items()):
        for metric in ("joint", "hit"):
            a, b, c, e, f, g = [
                mean(z[u + "_" + v + "_" + metric] for z in recs) for u in FACTORS for v in ("plain", "transposed")
            ]
            for k, delta in dict(
                pair=f - a,
                exchange=b - a,
                interaction=(g - f) - (b - a),
                unmask=g - e,
                select=g - b,
                total=g - a,
                restricted=g - f,
                self_change=e - c,
            ).items():
                effects[metric + "_" + k].append(delta)
            assert abs((f - a) + (b - a) + ((g - f) - (b - a)) - (g - a)) < 1e-12
        for key in FACTORS:
            hit = mean(z[key + "_transposed_hit"] for z in recs)
            win = mean(z[key + "_transposed_joint"] for z in recs)
            assert hit + 1e-12 >= win
    out = {k: infer(v) for k, v in effects.items()}
    for tag, a, b in (("select", "statement", "default"), ("unmask", "statement", "own")):
        c = d["contrasts"][a + "_transposed-" + b + "_transposed-joint"]
        assert max(abs(out["joint_" + tag][t] - c[t]) for t in ("lo", "delta", "hi")) < 1.0e-9
    return out


def data(split, sizes):
    study = {}
    for b in sizes:
        for name, _ in VIEWS:
            models = load(ROOT / "report" / split / str(b) / (name + ".json"))
            for spec, title in METHODS:
                row = models[spec]
                assert len(row["records"]) == (1 if spec == "frozen/recall" or split == "dev" else 3)
                eff = decompose(row)
                a = eff["joint_select"]
                s = row["scores"]
                if spec == "frozen/recall":
                    g = row["records"][0]["groups"]
                    print(
                        b,
                        name,
                        "reciprocal",
                        sum(r["enabled_all"] for r in g),
                        len(g),
                        "net of exchange",
                        round(100 * a["delta"], 1),
                        round(100 * a["lo"], 1),
                        round(100 * a["hi"], 1),
                    )
                study[b, name, title] = (s, eff)
    return study


def figure(study, split, sizes):
    fig = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round,line join=round]",
    ]
    add = fig.append

    def xy(x, y):
        return f"({x:.4f},{y:.4f})"

    def label(x, y, word, style=""):
        add(r"\node[inner sep=.5pt," + style + "] at " + xy(x, y) + "{" + word + "};")

    def line(x, y, u, v, opt):
        add(r"\draw[" + opt + "] " + xy(x, y) + " -- " + xy(u, v) + ";")

    def mark(x, y, j):
        if j == 0:
            add(r"\draw[fill=white,draw=ink!62,line width=.65pt] " + xy(x, y) + r" circle[radius=.058];")
        if j == 1:
            add(
                r"\fill[ochre!95!black] "
                + xy(x - 0.058, y - 0.058)
                + " rectangle "
                + xy(x + 0.058, y + 0.058)
                + ";"
            )
        if j == 2:
            add(r"\fill[teal] " + xy(x, y) + r" circle[radius=.070];")

    bold = r"font=\sffamily\bfseries\footnotesize"
    tiny = r"font=\sffamily\scriptsize"
    lims = [
        100 * study[b, name, "Frozen"][1]["joint_select"][w]
        for b in sizes
        for name, _ in VIEWS
        for w in ("lo", "hi")
    ]
    bound = (min(-10, -10 * ceil(-min(lims) / 10)), max(10, 10 * ceil(max(lims) / 10)))

    def xcoord(j, t):
        small, big = (0, 100) if j < 2 else bound
        assert small - 1e-8 <= t <= big + 1e-8
        return 2.65 + j * 4.63 + (3.82 if j < 2 else 3.58) * (t - small) / (big - small)

    height = 2.87 * len(sizes)
    label(0, height + 1.14, "How the reader selects a pair", bold + ",anchor=west")
    for j, (title, x) in enumerate(
        [("Two guesses", 5.76), ("First guess + context", 8.28), ("Proposal + context", 12.17)]
    ):
        mark(x, height + 1.14, j)
        label(x + 0.17, height + 1.14, title, "anchor=west")
    line(0, height + 0.83, 15.84, height + 0.83, "ink!70,line width=.48pt")
    for k, txt in enumerate([r"Exact match (\%)", r"Joint success (\%)", r"Joint change (pp)"]):
        label(
            (xcoord(k, 0) + xcoord(k, 100)) / 2 if k < 2 else (xcoord(k, bound[0]) + xcoord(k, bound[1])) / 2,
            height + 0.53,
            txt,
            bold,
        )
        for tick in (0, 25, 50, 75, 100) if k < 2 else range(bound[0], bound[1] + 1, 10):
            pos = xcoord(k, tick)
            line(
                pos,
                0.01,
                pos,
                height + 0.19,
                "ink!58,line width=.5pt" if k == 2 and tick == 0 else "ink!18,line width=.35pt",
            )
            label(pos, -0.25, ("$" + f"{tick:+}" + "$" if k == 2 and tick else str(tick)), tiny)
    for i, b in enumerate(sizes):
        y0 = height - 2.87 * i
        label(0.015, y0 - 1.336, f"{b}B", bold + ",anchor=west")
        for j, (name, view) in enumerate(VIEWS):
            y = y0 - 0.285 - 0.692 * j
            s, e = study[b, name, "Frozen"]
            label(0.660, y, view, "anchor=west")
            for k, key in enumerate(("_matched", "_transposed_joint")):
                vals = [xcoord(k, 100 * s[t + key]) for t in FACTORS]
                ys = [y + 0.130, y, y - 0.130]
                for t in [0, 1]:
                    line(vals[t], ys[t], vals[t + 1], ys[t + 1], "ink!34,line width=.48pt")
                for t in [0, 1, 2]:
                    mark(vals[t], ys[t], t)
            x, left, right = [xcoord(2, 100 * e["joint_select"][t]) for t in ("delta", "lo", "hi")]
            col = "teal" if e["joint_select"]["delta"] >= 0 else "ochre!92!black"
            line(left, y, right, y, col + ",line width=.85pt")
            for v in (left, right):
                line(v, y - 0.065, v, y + 0.065, col + ",line width=.65pt")
            add(r"\fill[" + col + "] " + xy(x, y) + r" circle[radius=.074];")
        line(0, y0 - 2.85, 15.77, y0 - 2.85, "ink!50,line width=.44pt")
    add(r"\end{tikzpicture}")
    name = "Development" if split == "dev" else "Held-out"
    add(
        r"\caption{"
        + name
        + (
            r" results for frozen readers. Left shows the share of episodes for which both readings "
            r"recover the target pair and reproduce each other's scores exactly after exchange. Center "
            r"shows joint success after exchange. Right compares selection from the clinician's proposal "
            r"with selection from two guesses, with paired 95\% source bootstrap intervals. All conditions "
            r"use the same masked word scorer.}"
        )
    )
    add(r"\label{fig:context}\end{figure*}")
    (PAPER / "context-plot.tex").write_text("\n".join(fig) + "\n")


def table(study, split, sizes):
    rows = [
        r"\begin{table*}[t]\centering\small",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}\toprule",
    ]
    for idx, pairs in enumerate([VIEWS[:2], VIEWS[2:]]):
        if idx:
            rows.append(r"\midrule")
        rows.extend(
            [
                r"& & \multicolumn{5}{c}{" + pairs[0][1] + r"} & \multicolumn{5}{c}{" + pairs[1][1] + r"} \\",
                r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
                r"Size & Reader & $G$ & $G^*$ & $C$ & $C^*$ & Hit & $G$ & $G^*$ & $C$ & $C^*$ & Hit\\\midrule",
            ]
        )
        for i, b in enumerate(sizes):
            if i:
                rows.append(r"\addlinespace[3pt]")
            for j, (_, tit) in enumerate(METHODS):
                row = [f"{b}B" if j == 0 else "", tit]
                for name, _ in pairs:
                    s, _ = study[b, name, tit]
                    values = [
                        s[u + "_" + v + "_joint"]
                        for u in ("default", "statement")
                        for v in ("plain", "transposed")
                    ]
                    row.extend(f"{t * 100:.1f}" for t in [*values, s["statement_transposed_hit"]])
                rows.append(" & ".join(row) + r"\\")
    who = (
        "Development data, first training seed."
        if split == "dev"
        else "Held-out data, with three runs averaged for each adapted reader."
    )
    rows.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{"
            + who
            + (
                r" Joint success in percent from the reader's first two guesses ($G$) or local context around "
                r"the clinician's proposal ($C$). A star denotes scoring with an exchange. Hit is individual "
                r"accuracy for $C^*$. Each column uses a deterministic reader, so these entries have a "
                r"different decoding budget from sampled verification.}"
            ),
            r"\label{tab:context}\end{table*}",
        ]
    )
    (PAPER / "context-table.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("sizes", nargs="*", type=int)
    opt = p.parse_args()
    sizes = opt.sizes or [4, 8]
    if opt.part == "test":
        assert sizes == [4, 8]
    s = data(opt.part, sizes)
    figure(s, opt.part, sizes)
    table(s, opt.part, sizes)
