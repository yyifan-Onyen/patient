"""Draw the supervision example and coverage from the registered training ledger."""

from statistics import mean

from .plots import PAPER
from .propagate import ROOT, SIZES, TRIALS, collect, fill, load, name, scope


def render():
    data = load(ROOT / "training.json")
    assert data == scope()
    question, approved, _ = collect(4, 27)
    group = [question[i] for i in (826, 827, 824, 825)]
    assert [q.claim for q in group] == ["cooking", "shopping"] * 2
    assert [approved.get(q) for q in group] == ["cooking", None, None, None]
    direct = fill(group, approved, "row")
    full = fill(group, approved, "crossed")
    assert [direct.get(q) for q in group] == ["cooking", "cooking", None, None]
    assert [full.get(q) for q in group] == ["cooking", "cooking", "shopping", "shopping"]
    out = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,text=ink,font=\sffamily\footnotesize,line cap=round]",
        r"\definecolor{sky}{HTML}{33649E}",
    ]
    add = out.append

    def point(x, y):
        return f"({x:.3f},{y:.3f})"

    def label(x, y, msg, arg=""):
        add(r"\node[inner sep=0pt," + arg + "] at " + point(x, y) + "{" + msg + "};")

    def step(x, y, n):
        label(
            x,
            y,
            str(n),
            r"circle,minimum width=.34cm,font=\sffamily\scriptsize\bfseries,text=white,fill=" + palette[n - 1],
        )

    def line(x, y, z, r, css="ink!25"):
        add(r"\draw[" + css + "] " + point(x, y) + "--" + point(z, r) + ";")

    palette = ("teal!88!black", "sky", "ochre!84!black")
    label(0.0, 3.69, "A   One verified reply", r"anchor=west,font=\sffamily\small\bfseries")
    label(8.05, 3.69, "B   Correction targets available for training", r"anchor=west,font=\sffamily\small\bfseries")
    line(7.66, -0.01, 7.66, 3.85, "ink!22")
    label(0.03, 3.03, "Patient account", r"anchor=west,font=\sffamily\footnotesize\bfseries")
    for q, x in [("Cooking last?", 3.65), ("Shopping last?", 6.1)]:
        label(x, 3.03, q, r"font=\sffamily\footnotesize\bfseries")
    line(0, 2.71, 7.23, 2.71)
    line(0, 1.37, 7.23, 1.37)
    line(0, 0.04, 7.23, 0.04)
    for i, txt in enumerate((r"Shopping first\\Cooking last", r"Cooking first\\Shopping last")):
        y = 2.04 - 1.33 * i
        label(0.03, y, txt, "align=left,anchor=west")
        for j in range(2):
            n = (1, 2, 3, 3)[i * 2 + j]
            x = (3.65, 6.1)[j]
            color = palette[n - 1]
            text = ("Yes.", "No, cooking.", "No, shopping.", "Yes.")[i * 2 + j]
            add(
                r"\fill[rounded corners=1.5pt,fill="
                + color
                + "!9] "
                + point(x - 1.12, y - 0.46)
                + " rectangle "
                + point(x + 1.12, y + 0.46)
                + ";"
            )
            step(x - 1.03, y + 0.38, n)
            label(x, y - 0.03, text, "text=" + color)
    x0, x1 = 10.93, 14.85
    for j in range(3):
        x = x0 + j * (x1 - x0) / 2
        line(x, 0.06, x, 3.06, "ink!19")
        label(x, 3.29, str(256 * j), r"font=\sffamily\scriptsize")
    for j, (a, txt) in enumerate(
        zip(("observed", "row", "crossed"), ("Observed", r"Same\\history", r"Both\\histories"), strict=True)
    ):
        y = 2.59 - j * 1.015
        step(8.23, y, j + 1)
        label(8.54, y, txt, "anchor=west,align=left")
        for b in SIZES:
            h = y + (0.195 if b == 4 else -0.195)
            c = palette[j]
            count = mean(data["labels"][name(b, a, t)]["negative"] for t in TRIALS)
            label(x0 - 0.15, h, f"{b}B", r"font=\sffamily\scriptsize,anchor=east")
            line(x0, h, x1, h, "ink!8,line width=2.8pt")
            x = x0 + (x1 - x0) * count / 512
            line(x0, h, x, h, f"{c},line width=2.8pt")
            label(15.93, h, f"{count:.1f}", r"font=\sffamily\footnotesize,anchor=east")
    add(r"\end{tikzpicture}")
    add(
        r"\caption{Completing missing corrections. (A) In one 4B training episode, only the first cell produced a reply that earned a reward. That confirmation tells us how to correct a different guess about the same history. If the two histories must have different final chores, it also determines both remaining replies. We shorten the notes and reorder the rows for display. (B) Number of distinct false statements with an available correction out of 512, averaged over three surveys. These counts measure training coverage.}"
    )
    add(r"\label{fig:coverage-positive}")
    add(r"\end{figure*}")
    (PAPER / "positive-figure.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    render()
