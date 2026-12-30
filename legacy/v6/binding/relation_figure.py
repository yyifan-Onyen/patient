"""Audit and draw simultaneous comparisons with the best reference score.

A single reader processes each question, including the public baselines.
The upper envelope takes a maximum over aggregate scores only.
"""

from argparse import ArgumentParser

import numpy as np

from . import entry_table as child
from . import relation_comparison as study
from . import relation_table as table
from .freeze import commit, hashof, load

METHODS = ("bridge", "cue", "weave", "inline", "both", "match", "bridge-field")
VIEWS = ("B", "nat")
SIZES = (4, 8)
NAMES = ("Spans", "Cue", "Move", "Inline", "Two ways", "Table", "Spans + field")
LOCK = "3911450251f4a773167b492f92f50fd488a6c289f92481ad36cf18b56740fda1"
COUNTS = {"B": 105, "nat": 112}


def verify(part, doc, plan):
    assert doc["plan"] == LOCK == hashof(plan)
    assert doc["part"] == part
    assert doc == load(study.ROOT / part / (hashof(doc) + ".json"))
    tests = doc["inference"]
    assert tests["tests"] == len(tests["differences"]) == COUNTS[part]
    assert tests["pairs"] == study.data.COUNT[part] and tests["n"] == study.SAMPLES
    assert len(doc["results"]) == 14
    limits = tests["coverage"]["0.975"]["limits"]
    index = {}
    for d, band in zip(tests["differences"], limits, strict=True):
        a, b = d["a"], d["b"]
        values = d["table"]
        assert sum(values) == tests["pairs"]
        shift = sum((i - 2) * n for i, n in enumerate(values)) / (2 * sum(values))
        assert abs(shift - d["mean"]) < 1e-10 and band[0] - 1e-10 <= shift <= band[1] + 1e-10
        index[(a, b)] = (d["mean"], band[0], band[1])
    assert len(index) == tests["tests"]
    output = {}
    for b in SIZES:
        ref = plan["comparisons"][part][str(b)]
        for m in METHODS:
            tag = f"{b}/{m}"
            z = doc["results"][tag]
            gap = z["gap"]
            controls = {k: index[tag, f"{b}/{k}"] for k in ref["retained"]}
            vals = np.min(list(controls.values()), axis=0)
            np.testing.assert_allclose([gap["point"], *gap["limits"]], vals, atol=1e-10)
            assert abs(z["score"] - gap["top"] - gap["point"]) < 1e-10
            assert set(gap["labels"]) == {k for k, a in controls.items() if abs(a[0] - gap["point"]) < 1.0e-10}
            assert set(z["extra"]) == set(ref["extra"])
            assert all(tuple(v) == index[tag, f"{b}/{k}"] for k, v in z["extra"].items())
            assert set(gap["labels"]) == set(gap["sensitivity"])
            for splits in gap["sensitivity"].values():
                assert set(splits) == set(plan["groups"][part])
                for axis, r in splits.items():
                    parts = r["items"]
                    names = plan["groups"][part][axis]
                    assert set(parts) == set(names)
                    for name, q in parts.items():
                        size = q["n"]
                        assert size == names.count(name)
                        weighted = (size * q["here"] + (len(names) - size) * q["omit"]) / len(names)
                        assert abs(weighted - gap["point"]) < 1e-10
                    om = [x["omit"] for x in parts.values()]
                    assert r["omission"] == [min(om), max(om)]
            output[tag] = z
    return output


def diagnostic(data):
    selected = {}
    for part in VIEWS:
        for b in SIZES:
            for tag in METHODS:
                cell = data[part][f"{b}/{tag}"]
                for ref, r in cell["gap"]["sensitivity"].items():
                    for group, d in r.items():
                        key = f"{part}/{b}/{tag}/{ref}/{group}"
                        selected[key] = dict(
                            n=len(d["items"]),
                            gap=cell["gap"]["point"],
                            weighted=d["balanced"],
                            leave_one=d["omission"],
                            negative=sum(q["here"] < 0 for q in d["items"].values()),
                            equal=sum(q["here"] == 0 for q in d["items"].values()),
                            lower=min(q["here"] for q in d["items"].values()),
                            upper=max(q["here"] for q in d["items"].values()),
                        )
    return selected


def coordinates(data):
    lows = [v["gap"]["limits"][0] * 100 for p in data.values() for v in p.values()]
    highs = [v["gap"]["limits"][1] * 100 for p in data.values() for v in p.values()]
    span = max([*highs, 5]) - min([*lows, -5])
    step = next(v for v in (5, 10, 15, 20, 25, 30, 40, 50) if span / v <= 5)
    a = int(np.floor(min([*lows, -5]) / step)) * step
    z = int(np.ceil(max([*highs, 5]) / step)) * step
    assert a <= min(lows) <= max(highs) <= z and a < 0 < z
    return a, z, step


def figure(data):
    assert set(METHODS) == set(study.FITS)
    assert set(child.NAMES) > set(METHODS)
    a, z, step = coordinates(data)
    tex = [
        r"\begin{figure*}[tp]\centering",
        r"\begin{tikzpicture}[x=.959cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]

    def pos(x, y):
        return f"({x:.4f},{y:.4f})"

    def mark(x, y, s, align="west", style=""):
        options = "inner sep=0pt,anchor=" + align + ("," + style if style else "")
        tex.append(r"\node[" + options + "] at " + pos(x, y) + "{" + s + "};")

    def line(x, y, u, v, sty):
        tex.append(r"\draw[" + sty + "] " + pos(x, y) + "--" + pos(u, v) + ";")

    def diamond(x, y, c):
        tex.append(
            r"\draw[line width=.72pt,draw="
            + c
            + ",fill=white] "
            + "--".join(pos(x + dx, y + dy) for dx, dy in ((-0.078, 0), (0, 0.078), (0.078, 0), (0, -0.078)))
            + "--cycle;"
        )

    def rect(x, y, w, h, c):
        tex.append(r"\fill[" + c + "] " + pos(x, y) + " rectangle " + pos(x + w, y + h) + ";")

    emph = r"font=\sffamily\small\bfseries"
    weak = r"font=\sffamily\scriptsize,text=ink!90"
    right = 16.45
    for pi, s in enumerate(VIEWS):
        top = 8.65 - 4.55 * pi
        mark(0.02, top, "Controlled B" if s == "B" else "NatRel", style=emph)
        line(0.02, top - 0.24, right, top - 0.24, "ink!40,line width=.5pt")
        yvals = [top - 0.5 - i * 0.41 - (0.15 if i >= 5 else 0.0) for i in range(len(METHODS))]
        rect(0.02, yvals[-1] - 0.20, right - 0.02, yvals[5] - yvals[-1] + 0.4, "ink!4")
        for j, label in enumerate(NAMES):
            mark(0.02, yvals[j], label)
        for ix, b in enumerate(SIZES):
            x0 = 2.9 + ix * 7.13
            w = 5.22

            def tr(value, x=x0, w=w):
                return x + w * (value - a) / (z - a)

            ref = data[s][f"{b}/{METHODS[0]}"]["gap"]["top"]
            mark(x0, top, f"Qwen3-{b}B", style=emph)
            mark(x0 + w + 0.98, top, f"Reference {100 * ref:.2f}" + r"\%", "east")
            for tick in range(a, z + 1, step):
                x = tr(tick)
                style = "ink!58,line width=.67pt" if tick == 0 else "ink!18,line width=.35pt"
                line(x, yvals[-1] - 0.2, x, top - 0.26, style)
                mark(x, yvals[-1] - 0.42, "$" + str(tick) + "$", "center", weak)
            for j, m in enumerate(METHODS):
                t = data[s][f"{b}/{m}"]["gap"]
                assert t["top"] == ref
                u = t["point"] * 100
                left, high = [tr(v * 100) for v in t["limits"]]
                y = yvals[j]
                c = "teal!93!black" if j < 5 else "ochre!90!black"
                line(left, y, high, y, f"{c},line width=.9pt")
                for f in left, high:
                    line(f, y - 0.057, f, y + 0.057, f"{c},line width=.6pt")
                if j < 5:
                    tex.append(r"\fill[" + c + "] " + pos(tr(u), y) + " circle (1.9pt);")
                else:
                    diamond(tr(u), y, c)
                value = format(u, "+.1f") if abs(u) >= 0.05 else "0.0"
                mark(x0 + w + 0.98, y, "$" + value + "$", "east")
    mark(8.2, 0.03, "Difference in paired success on changed questions (percentage points)", "center")
    tex.extend(
        [
            r"\end{tikzpicture}",
            r"""\caption{Differences from the best mean among the query-independent state baselines
in Table~\ref{tab:archive-comparison} and our replication of CarryKV. The reference is fixed across
histories within each panel. Dots use $K$ stored states. Diamonds mark two different interfaces.
Table uses an explicit mapping. Spans + field keeps a separate list and may answer twice.
The intervals cover comparisons within each dataset jointly, allowing for selection among
baselines. This analysis followed inspection of B.}
\label{fig:retained-comparison}\end{figure*}""",
        ]
    )
    return "\n".join(tex) + "\n"


def fake():
    """Exercise axes and label widths without touching the public paper."""
    rng = np.random.default_rng(1531)
    data = {}
    for s in VIEWS:
        rows = {}
        for b in SIZES:
            baseline = 0.65 if b == 4 else 0.85
            for k in METHODS:
                v = rng.uniform(-0.37, 0.18) if b == 4 else rng.uniform(-0.30, 0.09)
                d = dict(limits=[v - 0.06, v + 0.05], point=v, top=baseline)
                rows[f"{b}/{k}"] = dict(gap=d)
        data[s] = rows
    tex = figure(data)
    assert tex.count("circle (1.9pt)") == 20 and tex.count("--cycle") == 8
    return tex


def publish():
    assert study.lock() == LOCK
    plan = load(study.ROOT / "plan.json")
    data = {part: verify(part, study.assemble(part), plan) for part in VIEWS}
    summary = diagnostic(data)
    output = figure(data)
    stamp = dict(source=study.data.identity(__file__), publication=hashof(output), plan=LOCK, groups=summary)
    commit(study.ROOT / "diagnostic" / f"{hashof(stamp)}.json", stamp)
    (table.PAPER / "memory-gap.tex").write_text(output)
    for s, readings in data.items():
        for name, val in readings.items():
            d = val["gap"]
            print(s, name, d["labels"], *(round(x * 100, 2) for x in [val["score"], d["point"], *d["limits"]]))
    print(hashof(stamp))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("check", "publish"))
    args = parser.parse_args()
    if args.mode == "check":
        print("Simulated figure verified", hashof(fake()))
    else:
        publish()
