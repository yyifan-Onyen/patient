"""Appendix figure: what four patients who share a case say before and after GRPO, on examples picked by a rule.

For each 4B seed we take the clinician line whose share of identical replies across manners is the median of that seed,
so the examples are neither the best nor the worst ones. We print the most frequent of the eight replies.

    $OCD_PY -m analysis.voice_examples
"""

from collections import Counter
from itertools import combinations

import numpy as np

from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS, K

from .acl_interchange import blocks
from .acl_style import STYLES
from .acl_tables import write


def share(by):
    """Share of identical pairs of replies from different manners."""
    return float(np.mean([a == b for t, u in combinations([by[s] for s in STYLES], 2) for a in t for b in u]))


def median(lines):
    """Key of the line with the middle share. Equal shares are ordered by name."""
    ranked = sorted((share(by), key) for key, by in lines.items())
    return ranked[len(ranked) // 2]


def tex(text):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_")):
        text = text.replace(a, b)
    out, inside = "", False
    for c in text.replace("“", '"').replace("”", '"').replace("’", "'"):
        out += ("''" if inside else "``") if c == '"' else c
        inside ^= c == '"'
    return out


def box(number, key, before, after, item, value):
    said = item["prefix"][-1]["text"]
    rows = []
    for style in STYLES:
        cells = []
        for replies in (before, after):
            text, count = Counter(replies[style]).most_common(1)[0]
            cells.append(rf"{tex(text)} \textcolor{{black!55}}{{({count}/{K})}}")
        icon = rf"\raisebox{{-.28em}}{{\includegraphics[height=1.15em]{{figures/src/icons/{style}.pdf}}}}"
        rows.append(rf"{icon} {style.capitalize()} & {cells[0]} & {cells[1]} \\[3pt]")
    return [
        r"\begin{tcolorbox}[colback=white,colframe=black!35,boxrule=0.4pt,arc=2pt,left=4pt,right=4pt,top=3pt,"
        r"bottom=3pt,fontupper=\footnotesize,width=\textwidth]",
        rf"\textbf{{Seed {number}}} ({key[0]}). Identical replies across manners: {100 * share(before):.0f}\% before "
        rf"and {100 * value:.0f}\% after training.\par\smallskip",
        rf"\textit{{Patient:}} {tex(said)}\par",
        rf"\textit{{Clinician:}} {tex(item['line_' + key[1]])}\par\smallskip",
        r"\begin{tabularx}{\linewidth}{@{}p{1.95cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X@{}}",
        r" & \textbf{Untrained} & \textbf{Vanilla GRPO} \\[2pt]",
        *rows,
        r"\end{tabularx}",
        r"\end{tcolorbox}",
    ]


def main():
    items = {it["item_id"]: it for it in design("dev", "core")[1]}
    base, out = blocks("base"), []
    for number, seed in enumerate(SEEDS, 1):
        after = blocks(f"vanilla-{seed}")
        value, key = median(after)
        print(seed, key, f"{share(base[key]):.3f} -> {value:.3f}")
        out += box(number, key, base[key], after[key], items[key[0]], value)
    write(
        "voice_examples",
        [
            r"\begin{figure*}[p]",
            r"\centering",
            *out,
            r"\caption{Four 4B patients who share a case and differ only in their manner, before and after Vanilla "
            r"GRPO. For each seed we show the clinician line with the median share of identical replies across "
            r"manners, so the examples are neither the best nor the worst ones. Each cell holds the most frequent of "
            r"eight replies, verbatim, with its count. All cases are synthetic.}\label{fig:examples}",
            r"\end{figure*}",
        ],
    )


if __name__ == "__main__":
    main()
