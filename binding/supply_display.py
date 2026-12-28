"""Numerical views drawn from the locked complete-set diagnostic."""

import argparse
from pathlib import Path

import numpy as np

from . import supply as alg
from . import supply_run as run

STAMP = "8986fc47f356ed160c7be6bb55a19466388003d1848c6434e62fe713901cb5e5"
PAPER = Path("docs/paper/binding")
NAMES = {"direct": "Direct", "recall": "Recall", "merged": "Shared"}


def load():
    result = run.load(run.ROOT / "complete.json")
    assert result["design"] == run.verify() and run.hashof(result) == STAMP
    return result


def save(name, lines):
    path = PAPER / (name + ".tex")
    path.write_text("\n".join(lines) + "\n")
    print(path.name, len(lines))


def table(report):
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrrrrr@{}}\toprule",
        r"&&&\multicolumn{4}{c}{Fixed counts} & \multicolumn{4}{c}{Stop in blocks of} &\\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
        r"Need & LM & Prompt & Equal & Sum & Joint & Best & 8 & 4 & 2 & 1 & Pool\\\midrule",
    ]
    index = alg.GRID.index(alg.PRIMARY)
    for event in alg.EVENTS:
        if event == "mixed":
            out.append(r"\midrule")
        for b in run.MODELS:
            if b == 8:
                out.append(r"\addlinespace[.22em]")
            for i, mode in enumerate(run.CONDITIONS):
                key = f"{b}/{event}/{mode}"
                row = report["table"][key]
                name = ("One hit" if event == "hit" else "Both grades") if b == 4 and i == 0 else ""
                cells = [name, str(b) + "B" if i == 0 else "", NAMES[mode]]
                for x in ("equal", "sum", "product", "best", "block8", "block4", "block2", "block1"):
                    cells.append(f"{100 * row['average'][x][index]:.2f}")
                cells.append(str(row["attainable"]))
                out.append(" & ".join(cells) + r"\\")
    out += [
        r"\bottomrule\end{tabular*}",
        r"""\caption{Probability of collecting the required responses for every prompt within 32 new
draws per training episode (\%). Shared combines the identical recall prompts within each history.
Sum and Joint use a separate survey of 32 replies to maximize a predicted sum or product. Best
optimizes the fixed counts using the scoring pools themselves. The stopping rules need no survey.
Pool counts how many of the 256 episodes contain all required replies in the entire retained bank,
ignoring cost.}
\label{tab:supply}
\end{table*}""",
    ]
    save("supply-table", out)


def point(x, y):
    return f"({x:.5f},{y:.5f})"


def figure(report):
    out = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round,line join=round]",
    ]

    def note(x, y, msg, anchor="center", style=""):
        out.append(r"\node[inner sep=0pt,anchor=" + anchor + "," + style + "] at " + point(x, y) + " {" + msg + "};")

    def line(points, style):
        out.append(r"\draw[" + style + "] " + " -- ".join(point(x, y) for x, y in points) + ";")

    def draw(pts, direct):
        color = "ochre!88!black" if direct else "teal"
        line(pts, color + ",line width=1.05pt" + (",dash pattern=on 2.8pt off 1.65pt" if direct else ""))
        for x, y in pts:
            obj = (
                point(x - 0.059, y - 0.059) + " rectangle " + point(x + 0.059, y + 0.059)
                if direct
                else point(x, y) + " circle (2pt)"
            )
            out.append(r"\filldraw[draw=white,fill=" + color + ",line width=.48pt] " + obj + ";")

    y0 = 0.5
    h = 2.9
    lefts = (0.87, 4.37, 8.83, 12.33)
    width = 3.0
    grid = alg.GRID
    head = r"font=\sffamily\bfseries\footnotesize"
    note(0.03, 5.08, "Episodes covered by sequential sampling", anchor="west", style=head)
    for i, label in enumerate(("Direct verification", "Recall first")):
        a = (8.0, 12.40)[i]
        draw([(a, 5.08), (a + 0.43, 5.08)], i == 0)
        note(a + 0.63, 5.08, label, "west")
    for j, (title, event) in enumerate(
        (("At least one success per prompt", "hit"), ("Both grades per prompt", "mixed"))
    ):
        top = 70 if j == 0 else 14
        for i, b in enumerate(run.MODELS):
            base = lefts[i + 2 * j]
            if i == 0:
                note(base, 4.43, title, "west", head)
                line([(base, 4.16), (base + width * 2 + 0.50, 4.16)], "ink!58,line width=.48pt")
            note(base + width / 2, 3.86, f"Qwen3-{b}B")

            def xaxis(value, base=base):
                return base + width * (value - 8) / 88

            def yaxis(value, top=top):
                return y0 + h * value / top

            for tick in (0, 20, 40, 60) if j == 0 else (0, 4, 8, 12):
                line([(base, yaxis(tick)), (base + width, yaxis(tick))], "ink!22,line width=.35pt")
                if i == 0:
                    note(base - 0.103, yaxis(tick), str(tick) + r"\%", "east")
            for step in (8, 32, 64, 96):
                if step == 32:
                    line(
                        [(xaxis(step), y0), (xaxis(step), yaxis(top) - 0.06)], "ink!35,densely dotted,line width=.55pt"
                    )
                note(xaxis(step), 0.229, str(step))
            for mode in ("direct", "recall"):
                data = report["table"][f"{b}/{event}/{mode}"]["average"]["block1"]
                assert np.diff(data).min() > -1.0e-12
                pts = [(xaxis(budget), yaxis(100 * v)) for budget, v in zip(grid, data, strict=True)]
                draw(pts, mode == "direct")
    note(8.0, -0.238, "Graded replies available per episode")
    out += [
        r"\end{tikzpicture}",
        r"""\caption{A correct reply is easier to collect after hiding the suggestion. Collecting
both reward values for every prompt remains difficult. Each curve is the highest completion
probability for independent random orders of the recorded replies with immediate feedback and four
separate demands. Points show 8, 16, 32, 64 and 96 draws. Dotted lines mark the survey budget. The
two tasks use different vertical scales.}
\label{fig:supply}
\end{figure*}""",
    ]
    save("supply-figure", out)


def contrasts(report):
    names = report["tests"]["values"]
    out = []
    for b in run.MODELS:
        for event in alg.EVENTS:
            data = names[f"{b}/{event}/block1/recall-direct"]
            print(b, event, round(100 * data["point"], 4), [round(100 * x, 3) for x in data["interval"]])
            out.append(data["point"])
    assert out[0] > 0.4 and out[2] > 0.3
    diffs = [abs(x["point"]) for k, x in names.items() if k.endswith("/product-sum")]
    print("max product vs sum pp", 100 * max(diffs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("table", "figure", "check", "all"))
    task = p.parse_args().task
    bundle = load()
    if task in ("table", "all"):
        table(bundle)
    if task in ("figure", "all"):
        figure(bundle)
    contrasts(bundle)
