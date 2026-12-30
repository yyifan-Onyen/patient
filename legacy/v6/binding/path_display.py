"""Two matched accounts and the observed scope of a correction."""

import argparse
from pathlib import Path

from .freeze import hashof, load
from .path_scope import FORMS, ROOT, SIZES, validated

PAPER = Path("docs/paper/binding")
LABELS = ("Separate", "Joined", "Reference")


def draw(part):
    study = hashof(validated())
    data = [load(ROOT / part / f"scope-program-{b}.json") for b in SIZES]
    assert all(x["plan"] == study for x in data)
    assert data[0]["overall"] == data[1]["overall"]
    scores = data[0]["overall"]
    n = scores[FORMS[0]]["clause"]["n"]
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]

    def box(x, y, w, h, color):
        lines.append(rf"\fill[{color}] ({x:.3f},{y:.3f}) rectangle ++({w:.3f},{h:.3f});")

    def word(x, y, text, anchor="west", bold=False, color="ink"):
        fmt = r",font=\sffamily\footnotesize\bfseries" if bold else ""
        lines.append(
            rf"\node[inner sep=0pt,anchor={anchor},text={color}{fmt}] at ({x:.3f},{y:.3f})" + "{" + text + "};"
        )

    for x, w, title in (
        (0, 7.66, "A   Which key needs a correction?"),
        (8.08, 7.71, f"B   Sources with all 16 answers correct (of {n})"),
    ):
        word(x, 4.24, title, bold=True)
        box(x, 3.955, w, 0.018, "ink")
    word(0.04, 3.59, "My key links oak to first and elm to last.")
    word(0.04, 3.16, "Under oak I wrote baking. Under elm I wrote reading.")
    word(0.04, 2.63, "``You did the baking first. Is that right?''", bold=True)
    for i, (mine, theirs, answer, color) in enumerate(
        (("right", "backwards", "Yes.", "teal"), ("backwards", "right", "No, reading.", "ochre"))
    ):
        y = 1.92 - i * 1.11
        box(0.02, y - 0.66, 7.56, 1.02, color + "!6")
        box(0.02, y - 0.66, 0.052, 1.02, color)
        left = r"I got my key \textbf{" + mine + r"}, whereas"
        right = r"my neighbor got their key \textbf{" + theirs + "}."
        word(0.20, y + 0.055, left)
        word(0.20, y - 0.367, right)
        word(7.37, y - 0.15, answer, "east", True, color + "!79!black")
    word(8.1, 3.53, "Scope")
    centers = (11.06, 12.94, 14.82)
    for x, label in zip(centers, LABELS, strict=True):
        word(x, 3.53, label, "center")
    for k, (method, label) in enumerate((("global", "Full text"), ("sentence", "Sentence"), ("clause", "Clause"))):
        y = 2.86 - k * 0.73
        word(8.1, y, label)
        for x, task in zip(centers, FORMS, strict=True):
            d = scores[task][method]
            assert n == d["n"] == len(d["source"]) and sum(d["source"].values()) == d["solved"]
            v = d["solved"] / n
            box(x - 0.89, y - 0.32, 1.78, 0.64, f"teal!{int(10 + 90 * v)}")
            word(x, y, str(d["solved"]), "center", True, "white" if v >= 0.6 else "ink")
    word(8.1, 0.825, r"Reference replaces the explicit statements with")
    word(8.1, 0.414, r"``One of us gave a key backwards. The error was")
    word(8.1, 0.032, r"mine, not my neighbor's.''")
    lines.append(r"\end{tikzpicture}")
    group = "Development" if part == "dev" else "Evaluation"
    lines.append(
        r"\caption{" + group + r" test of speaker attribution. An example is shortened for display. "
        r"The two variants use the same words. Each source must pass both assignments of a mistake, both speaker "
        r"orders and the four history--statement combinations. The fitted rule is identical in all six surveys.}"
        r"\label{fig:attribution}\end{figure*}"
    )
    (PAPER / "ownership-figure.tex").write_text("\n".join(lines) + "\n")
    print("Attribution", part, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    draw(p.parse_args().part)
