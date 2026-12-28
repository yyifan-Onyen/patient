"""A fixed run, a complete version space and paired perturbations."""

import argparse
from pathlib import Path

from .freeze import load
from .referent_eval import TAG
from .route_fit import ROOT, results
from .route_revision import NAME

HERE = Path("docs/paper/binding")
METHODS = ("local", "window", "referent", "both")
SHIFTS = (
    ("Clean", "main"),
    ("Neighbour's key", "reverse-aside"),
    ("Two bookings", "unrelated-flip"),
    ("Bookings", "once-flip"),
    ("Travel diary", "parallel-flip"),
)


def draw(part):
    arc = load(results(4, 27))["results"]["balanced"]["history"]
    other = load(ROOT / f"{NAME}-{part}.json")
    metrics = load(ROOT / f"{TAG}-{part}.json")
    assert len(arc) == 4
    n = metrics["main"]["local"]["n"]
    for c, r in other.items():
        assert r["local"]["predictions"] == metrics[c]["local"]["predictions"]
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]

    def write(x, y, label, align="west", style="", font="footnotesize"):
        lines.append(
            rf"\node[inner sep=0pt,anchor={align},font=\sffamily\{font}{style}] at ({x:.3f},{y:.3f})"
            + "{"
            + str(label)
            + "};"
        )

    def rect(x, y, w, h, color):
        lines.append(rf"\fill[{color}] ({x:.3f},{y:.3f}) rectangle ++({w:.3f},{h:.3f});")

    write(0, 3.69, "A   Programs still possible", style=r"\bfseries")
    write(7.95, 3.69, r"B   Joint success under a reported reversal (\%)", style=r"\bfseries")
    rect(0, 3.39, 7.42, 0.016, "ink")
    rect(7.95, 3.39, 7.88, 0.016, "ink")
    for j, label in enumerate(("Closest", "First key", "Own key")):
        write(1.35 + 1.75 * (j + 0.5), 3.08, label, "center")
    write(0, 3.08, "Score")
    write(7.35, 3.08, r"$|V|$", "east")
    stages = [("Prior", list(range(12)))] + [(str(row[2]), row[3]) for row in arc]
    for k, (score, ids) in enumerate(stages):
        y = 2.51 - 0.55 * k
        color = r"\textcolor{ochre!78!black}" if score == "0" else r"\textcolor{ink}"
        write(0.41, y, color + "{" + score + "}", "center")
        write(7.35, y, len(ids), "east", r"\bfseries")
        for i in range(12):
            x = 1.55 + 1.75 * (i // 4) + 0.386 * (i % 4)
            keep = i in ids
            shade = "teal" if keep else "ink!11"
            if k == 0:
                shade = "ink!66"
            rect(x - 0.142, y - 0.15, 0.284, 0.3, shade)
            if k == 4 and keep:
                write(x, y, r"\textcolor{white}{$\ast$}", "center")
    write(8, 3.08, "Account")
    for col, name in enumerate(("Base", "Span", "Topic", "Both")):
        write(11.43 + col * 1.25, 3.08, name, "center")
    for j, (label, name) in enumerate(SHIFTS):
        y = 2.51 - 0.55 * j
        write(8, y, label)
        for col, method in enumerate(METHODS):
            value = metrics[name][method]["correct"]
            assert metrics[name][method]["n"] == n
            x = 11.43 + col * 1.25
            alpha = int(10 + 76 * value / n)
            rect(x - 0.585, y - 0.234, 1.17, 0.468, f"teal!{alpha}")
            color = "white" if alpha > 67 else "ink"
            number = f"{100 * value / n:.1f}" if value != n else "100"
            write(x, y, rf"\textcolor{{{color}}}{{{number}}}", "center")
    stage = "Development" if part == "dev" else "Test"
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{A correct program can still rely on fragile text processing. "
            r"\textbf{A} Each square is one program. The first observed score of zero eliminates half of them "
            r"(4B training survey, seed 27). The last program uses the speaker's own key and accepts corrections. "
            rf"\textbf{{B}} {stage}, {n} episodes per row. "
            r"All four readers use the chosen program settings with revised parsing. "
            r"Span searches for the two entries in a short passage. Topic restricts what can trigger a reversal. "
            r"Only the first booking example includes the word \emph{two}. A correction to a separate diary "
            r"mentions a key belonging to the same speaker.}",
            r"\label{fig:scope}",
            r"\end{figure*}",
        ]
    )
    (HERE / "active-display.tex").write_text("\n".join(lines) + "\n")
    print(stage, n, len(lines), "figure lines")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    draw(p.parse_args().part)
