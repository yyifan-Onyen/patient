"""Training-only estimates and uncertainty. All units per thousand priority slots."""

from pathlib import Path

from .freeze import hashof, load
from .initial_value import EFFECTS, METHODS, ROOT

PAPER = Path("docs/paper/binding")
LEGEND = {
    "uniform": "Uniform",
    "hard": "Difficulty",
    "uncertain": "Uncertainty",
    "paired": "Paired",
    "shuffle": "Shuffled",
    "exact": "Matched",
    "opportunity": "Mixed reward",
    "decoupled": "Mixed, shuffled",
    "own": "Mixed, own",
    "signal": "Correction",
    "signalshuffle": "Correction, shuffled",
}


def line(seq):
    return " & ".join(seq) + r"\\"


def numbers(x):
    return f"{1000 * x:.2f}"


def tabulate(records):
    s = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
        r"&\multicolumn{3}{c}{Qwen3-4B}&\multicolumn{3}{c}{Qwen3-8B}\\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        line(["Practice"] + ["One error", "Both", "Mixed group"] * 2),
        r"\midrule",
    ]
    for method in METHODS:
        if method in ("paired", "opportunity", "signal"):
            s.append(r"\addlinespace[2pt]")
        s.append(
            line(
                [LEGEND[method]]
                + [numbers(r["probabilities"][method]["average"][k]) for r, _ in records for k in EFFECTS]
            )
        )
    s.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Expected occurrences per thousand draws of a prompt from the prioritized half of the "
            r"training schedules. Each prompt is evaluated at the frozen policy with independent replies. "
            r"One error counts episodes with an error only on that prompt. Mixed group counts a fresh group "
            r"with both rewards. Both requires both events for the same selected prompt. The table averages the "
            r"three schedules for each condition.}\label{tab:conditional}\end{table*}",
        ]
    )
    (PAPER / "initial-rates.tex").write_text("\n".join(s) + "\n")


def uncertainty(records):
    s = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}\toprule",
        r"& & \multicolumn{2}{c}{Paired}&\multicolumn{2}{c}{Shuffled}&\multicolumn{2}{c}{Difference}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        line(["Size", "Event"] + ["Rate", "Interval"] * 3),
        r"\midrule",
    ]
    for pilot, x in records:
        for event, text in (("rescue", "One error"), ("both", "Both")):
            row = [str(pilot["size"]) + "B", text]
            for key in ("paired", "shuffle", "difference"):
                y, lo, hi = x["result"][event][key]
                assert lo <= y <= hi
                row.extend([numbers(y), f"$[{numbers(lo)},\\,{numbers(hi)}]$"])
            s.append(line(row))
    s.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Simultaneous 95\% intervals per thousand prioritized slots. "
            r"Only the independent diagnostic replies vary. To bound differences we remove the mass shared by "
            r"both schedules before calculating the intervals. Small positive lower bounds can round to zero.}"
            r"\label{tab:conditional-ci}\end{table*}",
        ]
    )
    (PAPER / "initial-bounds.tex").write_text("\n".join(s) + "\n")


def draw(records):
    out = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=.965cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]

    def text(x, y, t, style="", anchor="west"):
        out.append(r"\node[anchor=" + anchor + ",inner sep=0pt," + style + f"] at ({x:.4f},{y:.4f})" + "{" + t + "};")

    def line(x, y, v, w, opt):
        out.append(r"\draw[" + opt + f"] ({x:.4f},{y:.4f}) -- ({v:.4f},{w:.4f});")

    def marker(x, y, solid):
        shade = "teal" if solid else "white"
        edge = "teal!85!black" if solid else "ink!78"
        out.append(
            r"\filldraw[fill=" + shade + ",draw=" + edge + f",line width=.7pt] ({x:.4f},{y:.4f}) circle (2.06pt);"
        )

    show = ["hard", "shuffle", "exact", "paired", "opportunity", "signal"]
    for j, m in enumerate(show):
        text(0.0, 3.37 - 0.464 * j, LEGEND[m], r"font=\sffamily\footnotesize\bfseries" if m == "paired" else "")
    text(0, 4.02, "Sampling rule", r"font=\sffamily\footnotesize\bfseries")
    for index, (pilot, _) in enumerate(records):
        start = 2.82 + 7.0 * index
        width = 4.42
        maximum = 45 if index == 0 else 180
        text(start, 4.02, "Qwen3-" + str(pilot["size"]) + "B", r"font=\sffamily\footnotesize\bfseries")
        for mk, offset in ((True, 5.07), (False, 6.21)):
            marker(start + offset, 4.02, mk)
        for z in range(4):
            coord = start + width * z / 3
            line(coord, 0.695, coord, 3.62, "ink!29,line width=.4pt" if z == 0 else "ink!16,line width=.37pt")
            text(coord, 0.454, str(maximum * z // 3), r"font=\sffamily\footnotesize", anchor="center")
        for j, m in enumerate(show):
            y = 3.37 - 0.464 * j
            r = pilot["probabilities"][m]["average"]
            va, vb = r["rescue"] * 1000, r["both"] * 1000
            assert 0 <= vb <= va <= maximum
            xa, xb = start + width * va / maximum, start + width * vb / maximum
            line(xb, y, xa, y, "ink!51,line width=1.15pt")
            marker(xa, y, False)
            marker(xb, y, True)
            text(start + 5.48, y, f"{vb:.1f}", "text=teal!73!black", anchor="east")
            text(start + 6.62, y, f"{va:.1f}", "text=ink!87", anchor="east")
    line(0, 3.723, 16.45, 3.723, "ink!39,line width=.54pt")
    marker(2.82, 0.01, False)
    text(3.04, 0.01, "Only the selected prompt fails")
    marker(9.03, 0.01, True)
    text(9.25, 0.01, "Also yields both rewards in eight fresh draws")
    out.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{What did the sampler select? Rates per thousand prioritized slots at the frozen policy. "
            r"The panels use different horizontal scales. When markers overlap, the numbers retain both rates. "
            r"Mixed reward uses Eq.~\ref{eq:opportunity}. Correction gives priority to prompts where successful "
            r"corrections compete with unqualified agreement (Appendix~\ref{sec:opportunity-check}).}",
            r"\label{fig:initial}\end{figure*}",
        ]
    )
    (PAPER / "initial-figure.tex").write_text("\n".join(out) + "\n")


def main():
    d = []
    for b in (4, 8):
        x = load(ROOT / f"diagnosis-{b}.json")
        y = load(ROOT / f"sharing-{b}.json")
        assert hashof(x) == y["setup"] and x["conditions"] == list(METHODS)
        d.append((x, y))
    tabulate(d)
    uncertainty(d)
    draw(d)
    print("Tables and figure written.")


if __name__ == "__main__":
    main()
