"""Regenerate the appendix directly from fixed estimates and independent counts."""

from argparse import ArgumentParser
from pathlib import Path

from . import dated_cohort as sims
from . import dated_predict as f
from . import dated_score as s
from .freeze import hashof, load

TEX = Path(__file__).resolve().parents[1] / "docs" / "paper" / "binding"
VERIFIED = {
    "plan": "b88695cb0e8f4aec601c934a43248050d48e5548f338c669ba5bdbc3cf3b5024",
    "proof": "00afe0a60fb5f9b13ebd68c0cd55fb8ebfe5d36ccc202b3de4f49b346ef9ffbd",
    "metrics": "35e1176dea11831659a5170aaeed7eef76b9bb4dea87738968d6bd2e23f095a9",
    "recount": "3e7c1204b7310e94e7f0c4938a4bf7dac09bd4a776e31555e2ddafdb509222da",
    "scope": "9edc199d331acaa48794987d97f76b7bf1938f22d8bfec738df88a72a568dba4",
}

DESCRIPTIONS = {
    "active": "Any social activity",
    "second": "Second activity",
    "voluntary": "No support role",
    "exercise": "Any exercise",
    "deliberate": "Intentional exercise",
    "slept-seven": r"Sleep $\ge7$ hours",
    "short": r"Sleep $<6$ hours",
    "after-midnight": "Up after midnight",
    "worked": "Any work",
    "overtime": r"Work $>9$ hours",
    "outside": "Not home cooked",
}


def readings():
    objs = {}
    for k, expected in VERIFIED.items():
        doc = load(sims.OUT / (k + ".json"))
        assert hashof(doc) == expected, k
        objs[k] = doc
    record = objs["metrics"]
    o, sample = [record[k] for k in ("official", "synthetic")]
    for arm in f.ARMS:
        t = sample["scores"][arm]
        v, n, a, m = objs["recount"]["totals"][arm]
        assert v / n == t["pooled"]["accuracy"] and a / m == t["pooled"]["four"]
        assert n == 1_105_920 and m == 57_809
        u = o["scores"][arm]
        assert abs(sum(u["hits"]) / 8640 - u["overall"]["forced"]) < 1e-12
        assert abs(sum(u["answered"]) / 8640 - u["overall"]["coverage"]) < 1e-12
    assert sum(o["scores"][f.LOCAL]["hits"]) == 8022
    assert len(sample["tests"]["comparisons"]) == 28 and len(o["tests"]["comparisons"]) == 39
    return o, sample


def percent(x):
    return f"{100 * x:.2f}"


def table(old, new):
    lines = [
        r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.6pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{Released diaries} & \multicolumn{4}{c}{New simulation}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Reader & All & $F_{0.5}$ & By count & Answered & All & Stable & Changed & Local minus reader\\
\midrule"""
    ]
    groups = (
        (f.REF, f.GRID),
        (f.SAME, f.RF, f.ET),
        (f.KERNEL, f.TREES, f.REG),
        (f.FIXED, f.HARD, f.NOVEL, f.ANON),
        (f.MIX, f.LOCAL),
    )
    assert sorted(a for g in groups for a in g) == sorted(f.ARMS)
    gaps = {r["right"]: r for r in new["tests"]["comparisons"] if r["metric"] == "four" and r["left"] == f.LOCAL}
    for idx, group in enumerate(groups):
        if idx:
            lines.append(r"\addlinespace[3pt]")
        for key in group:
            u = old["scores"][key]["overall"]
            v = new["scores"][key]["pooled"]
            values = [u[k] for k in ("forced", "published", "aggregated", "coverage")]
            values.extend(v[k] for k in ("accuracy", "stable", "four"))
            row = [key] + [percent(x) for x in values]
            if key == f.LOCAL:
                row = [r"\textbf{" + z + "}" for z in row]
                interval = "---"
            else:
                item = gaps[key]
                assert abs(item["estimate"] - new["scores"][f.LOCAL]["pooled"]["four"] + v["four"]) < 1e-11
                low, high = map(percent, item["interval"])
                interval = rf"$+{percent(item['estimate'])}\;[{low},{high}]$"
            lines.append(" & ".join([*row, interval]) + r"\\")
    lines.append(r"""\bottomrule
\end{tabular*}
\caption{Predicting answers from diary entries. All gives accuracy before abstention. The next three
columns use the public selective score, its count-based variant and the fraction answered. Stable and
Changed require all four answers for a person and question. The rightmost column compares Changed in
percentage points with simultaneous 95\% intervals. Only the first two rows receive five votes in place
of the diary. The release comparison is retrospective.}
\label{tab:daily}
\end{table*}""")
    return "\n".join(lines) + "\n"


def fig(new):
    """Separate single-night decisions from the event used in the question."""
    z = new["scores"][f.LOCAL]["daily"]
    assert set(z) == set(DESCRIPTIONS)
    assert z["slept-seven"][3] == [43838, 57109]
    lines = [
        r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}[x=1cm,y=1cm,text=ink,font=\sffamily\footnotesize,
  every node/.style={inner sep=.5pt},line cap=round]"""
    ]

    def label(x, y, t, opt="anchor=west"):
        lines.append(rf"\node[{opt}] at ({x:.3f},{y:.3f})" + "{" + t + "};")

    def rect(x, y, w, h, c):
        if w > 0.001 and h > 0.001:
            lines.append(rf"\fill[{c}] ({x:.3f},{y:.3f}) rectangle ++({w:.4f},{h:.3f});")

    def rule(x, y, a, b, c="ink!30,line width=.45pt"):
        lines.append(rf"\draw[{c}] ({x:.3f},{y:.3f})--({a:.3f},{b:.3f});")

    title = r"anchor=west,font=\sffamily\small\bfseries"
    label(0, 6.46, r"A\quad Seven nights", title)
    label(6.45, 6.46, r"B\quad When the monthly answer is correct", title)
    rule(6.08, 0.13, 6.08, 6.6)
    label(0, 5.89, r"Probability of less than six hours")
    for i in range(7):
        x = 0.08 + 0.80 * i
        p = 0.4 if i in (1, 4, 5) else 0.0
        rect(x, 4.38, 0.635, 1.03, "ink!9")
        rect(x, 4.38, 0.635, p * 1.03, "ochre")
        label(x + 0.318, 4.96, f"{p:g}", "")
        label(x + 0.318, 4.11, str(i + 1), r"font=\sffamily\scriptsize")
    label(0, 3.51, r"Which count is most likely?", r"anchor=west,font=\sffamily\footnotesize\bfseries")
    for i, (v, p) in enumerate(zip(("None", "1 or 2", "3 or more"), (0.216, 0.720, 0.064), strict=True)):
        y = 2.98 - 0.51 * i
        label(0, y, v)
        rect(1.54, y - 0.135, 3.02, 0.27, "ink!7")
        rect(1.54, y - 0.135, 3.02 * p, 0.27, "teal" if i == 1 else "ink!57")
        label(5.52, y, f"{100 * p:.1f}" + r"\%", "anchor=east")
    rule(0, 1.54, 5.55, 1.54)
    label(0, 1.08, "Choose each night first")
    label(5.52, 1.08, r"\textbf{None}", "anchor=east")
    label(0, 0.50, "Add probabilities by count")
    label(5.52, 0.50, r"\textbf{1 or 2}", "anchor=east,text=teal")
    x0 = 9.51
    w = 4.05
    rect(6.47, 5.76, 0.27, 0.23, "teal")
    label(6.87, 5.88, "All days right")
    rect(9.45, 5.76, 0.27, 0.23, "ochre!80")
    label(9.86, 5.88, "At least one error")
    label(14.60, 5.88, r"\textbf{All right}", "anchor=east")
    label(15.79, 5.88, r"\textbf{Total}", "anchor=east")
    for value in (0, 0.50, 1.0):
        x = x0 + w * value
        rule(x, 0.41, x, 5.53, "ink!23,line width=.4pt")
        label(x, 0.16, f"{100 * value:.0f}" + r"\%", r"font=\sffamily\scriptsize")
    ordered = sorted(z, key=lambda k: -z[k][5][0])
    for i, k in enumerate(ordered):
        y = 5.31 - i * 0.468
        t = z[k]
        m, d = t[2]
        hit, den = t[5]
        miss, n = t[3]
        assert den == d == 61440 and n == m == hit + miss
        label(6.44, y, DESCRIPTIONS[k])
        rect(x0, y - 0.127, w * hit / d, 0.254, "teal")
        rect(x0 + w * hit / d, y - 0.127, w * miss / d, 0.254, "ochre!80")
        label(14.60, y, f"{100 * hit / d:.1f}", "anchor=east")
        label(15.79, y, f"{100 * m / d:.1f}", "anchor=east")
    lines.append(r"""\end{tikzpicture}
\caption{A correct answer can conceal errors about specific days. (A) Three independent uncertain
nights. (B) Each bar spans the fraction of 61,440 new diaries with a correct answer to the
corresponding question. Its first part requires every applicable daily decision to be correct as well.
Days with no applicable event satisfy this check vacuously. A decision uses a marginal probability of
at least 0.5. A question may depend on more than one kind of event.}
\label{fig:days}
\end{figure*}""")
    return "\n".join(lines) + "\n"


def main():
    p = ArgumentParser()
    p.add_argument("mode", choices=("publish", "check"))
    arg = p.parse_args()
    old, new = readings()
    print("Verified", len(VERIFIED), "artifacts", len(f.ARMS), "arms")
    for k, sname in zip(sims.DAILY, s.MAP, strict=True):
        print(k, sname, *(round(x / y, 5) for x, y in new["scores"][f.LOCAL]["daily"][k]))
    for name, content in [("dated-table", table(old, new)), ("dated-figure", fig(new))]:
        target = TEX / (name + ".tex")
        if arg.mode == "publish":
            target.write_text(content)
        assert target.read_text() == content
        print(target.name, hashof(content))


if __name__ == "__main__":
    main()
