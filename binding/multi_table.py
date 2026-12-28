"""Typeset the public-diary experiment directly from registered outputs."""

from pathlib import Path

import numpy as np

from . import multi_model as md
from . import multi_plan as plan
from . import multi_report as results
from .freeze import hashof, load

MAIN = "0fe4c4c3c52cdb117ec6f17bd74a38e221a5142f6436dfc6c3bbf8bdbbb2ca2e"
EXTRA = "1d98cc11d237032b6feb987b2f63c73f2a28563354aaf91a34c3d072f2773f2c"
PAPER = Path("docs/paper/binding")
LABELS = (
    r"Sleep $\geq$ 7 hours",
    "Long workdays",
    "Home cooking",
    "Exercise frequency",
    "Weekend work",
    "Kept social plans",
    "Target bedtime",
    "Social trend",
    "Meal baseline",
    "Late nights",
    "Missed exercise",
    "Unplanned events",
    "Missing workouts",
    "Missing work logs",
    "Type of activity",
    "Reason for meeting",
    "Outside food",
    "Short nights",
)


def source():
    overall = load(results.OUT / f"{MAIN}.json")
    extra = load(results.OUT / "pairs" / f"{EXTRA}.json")
    assert overall["plan"] == extra["plan"] == plan.verify()
    assert hashof(overall) == MAIN and hashof(extra) == EXTRA
    return overall, extra


def table(main):
    methods = [
        ("English, direct prompt", "gpt-5.4-direct", "GPT-5.4"),
        ("", "gemini_p2-direct", "Gemini"),
        ("", "qwen3-235b-a22b-2507", "Qwen3"),
        ("", "deepseek-v3.2", "DeepSeek"),
        ("English, schema prompt", "gpt-5.4-schema-aware", "GPT-5.4"),
        ("", "gemini_p2-schema-aware", "Gemini"),
        ("", "qwen3-235b-a22b-2507-schema-aware", "Qwen3"),
        ("", "deepseek-v3.2-schema-aware", "DeepSeek"),
        ("Extracted votes", "struct-extracted", "LLM"),
        ("", "DSNBF-extracted", "DSNBF"),
        ("", "answer-grid-extracted", "Grid"),
        ("Computed votes", "struct-oracle", "LLM"),
        ("", "DSNBF-direct", "DSNBF"),
        ("", "answer-grid-direct", "Grid"),
        ("English, trained", "totals", "Totals"),
        ("", "mean-shuffled", "Random dates"),
        ("", "linked", "Same dates"),
        ("Components", "nominal", "Mixed kernel"),
        ("", "linear", "Linear kernel"),
        ("", "ordered", "Ordered"),
    ]
    first = r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{4.8pt}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Input & Reader & All & Kept & On kept & $F_{0.5}$ & Gap [95\% SI]\\
\midrule"""
    lines = [first]
    stats = main["estimates"]
    contrasts = {t["b"]: t for t in main["intervals"]["comparisons"] if t["a"] == md.PRIMARY}
    for ix, (kind, key, display) in enumerate(methods):
        if key not in stats:
            key += "-direct"
        if kind and ix > 0:
            lines.append(r"\midrule")
        row = stats[key]["scores"]
        gap = "--"
        if key in contrasts:
            data = contrasts[key]
            gap = (
                f"{100 * data['estimate']:.2f} "
                + r"["
                + r",\,".join(f"{100 * v:.2f}" for v in data["simultaneous"])
                + "]"
            )
        values = [kind, display] + [f"{100 * row[k]:.2f}" for k in ("forced", "coverage", "selective", "f05")] + [gap]
        if key == md.PRIMARY:
            values = [r"\textbf{" + z + "}" if z and z != "--" else z for z in values]
        lines.append(" & ".join(values) + r" \\")
    lines.append(r"""\bottomrule
\end{tabular}
\caption{Multi-Source Memory Benchmark, 18 questions about each of 120 people in four versions.
\emph{All} requires an answer, \emph{Kept} is coverage and \emph{On kept} averages accuracy across questions
with at least one retained answer. The last column gives Same dates minus each reader on All, in percentage
points, with simultaneous intervals (SI). Bold marks the registered reader. The last three rows decompose
it. Prompt and LLM outputs are the authors' archived generations, scored again here. Grid and the three
trained diary readers are ours.}
\label{tab:public-memory}
\end{table*}""")
    (PAPER / "public-diary-values.tex").write_text("\n".join(lines) + "\n")


def pict(main, pairs):
    controls = pairs["controls"]["direct"]
    raw = main["estimates"]
    first = 100 * (np.array(raw[md.PRIMARY]["per_question"]) - raw[plan.PERMUTED]["per_question"])
    second = (
        100
        * (np.array(controls["out"][md.PRIMARY]["scores"]) - controls["out"][plan.PERMUTED]["scores"])
        / controls["pairs"]
    )
    assert len(first) == len(second) == len(LABELS)
    items = [
        r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}[font=\sffamily\footnotesize,text=ink,x=1cm,y=1cm,line cap=round]"""
    ]
    put = items.append

    def text(x, y, s, style=""):
        put(r"\node[inner sep=.45pt," + style + f"] at ({x:.4f},{y:.4f})" + r"{" + s + "};")

    def line(x, y, a, b, o):
        put(rf"\draw[{o}] ({x:.4f},{y:.4f})--({a:.4f},{b:.4f});")

    strong = r"font=\sffamily\bfseries\footnotesize"
    small = r"font=\sffamily\scriptsize"
    left = "anchor=west"
    right = "anchor=east"
    text(0, 8.83, "Question", strong + "," + left)
    text(6.54, 8.83, "One diary", strong)
    text(12.05, 8.83, "Both diaries", strong)
    text(15.81, 8.83, "Pairs", strong + "," + right)
    line(0, 8.50, 15.82, 8.50, "ink!60,line width=.5pt")
    grid = np.array([-20, 0, 20, 40])

    def scaled(p, x):
        return 4.11 + 5.42 * p + 0.068 * (x + 20)

    for p in (0, 1):
        for z in grid:
            x = scaled(p, z)
            line(x, 0.19, x, 7.85, "ink!51,line width=.5pt" if not z else "ink!17,line width=.35pt")
            text(x, 8.16, f"${z:+d}$" if z else "0", small)
    for order, idx in enumerate(np.argsort(-first, kind="stable")):
        y = 7.61 - 0.423 * order
        text(0.01, y, main["questions"][idx], left + ",text=ink!70," + small)
        text(0.91, y, LABELS[idx], left)
        text(15.81, y, f"{int(controls['pairs'][idx]):,}", right)
        for p, delta in enumerate((first[idx], second[idx])):
            zero = scaled(p, 0)
            x = scaled(p, delta)
            color = "teal!94!black" if delta >= 0 else "ochre!87!black"
            width = 1.45
            line(zero, y, x, y, color + f",line width={width}pt")
            if delta >= 0:
                put(rf"\fill[{color}] ({x:.4f},{y:.4f}) circle (1.65pt);")
            else:
                put(rf"\fill[{color}] ({x - 0.055:.4f},{y - 0.055:.4f}) rectangle ({x + 0.055:.4f},{y + 0.055:.4f});")
            side = 1 if x - zero >= 0 else -1
            if delta < -8.0:
                side = 1
                x = zero
            num = f"{delta:+.1f}" if abs(delta) >= 0.05 else "0.0"
            text(
                x + 0.11 * side,
                y,
                "$" + num + "$",
                ("anchor=west" if side > 0 else "anchor=east") + ",text=" + color + "," + small,
            )
    line(0, 0.13, 15.82, 0.13, "ink!50,line width=.5pt")
    put(r"""\end{tikzpicture}
\caption{Change in accuracy with real dates relative to 32 random alignments, in points. Left, all
individual records. Right, both answers must be correct for two people whose five computed votes coincide
but whose labels differ. Counts include overlapping pairs. An improvement for one diary can mask a loss on
the hard pairs (F3). These question-level comparisons are exploratory.}
\label{fig:public-diary}
\end{figure*}""")
    (PAPER / "public-diary-chart.tex").write_text("\n".join(items) + "\n")


if __name__ == "__main__":
    base, extra = source()
    table(base)
    pict(base, extra)
    print(MAIN, EXTRA)
