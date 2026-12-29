"""Appendix figure: what four patients who share a case say before and after GRPO, on examples picked by a rule.

For each 4B seed we take the clinician line whose share of identical replies across manners is the median of that seed
of Vanilla GRPO, so the examples are neither the best nor the worst ones. We print the most frequent of the eight
replies. The sum of two updates answers the same lines.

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

SUM = "cross-4b/sum50_75"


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


def box(number, key, columns, item):
    """``columns`` maps a policy to its replies to this line, by manner."""
    said = item["prefix"][-1]["text"]
    rows = []
    for style in STYLES:
        cells = []
        for replies in columns.values():
            text, count = Counter(replies[style]).most_common(1)[0]
            cells.append(rf"{tex(text)} \textcolor{{black!55}}{{({count}/{K})}}")
        icon = rf"\raisebox{{-.28em}}{{\includegraphics[height=1.15em]{{figures/src/icons/{style}.pdf}}}}"
        rows.append(rf"{icon} {style.capitalize()} & {' & '.join(cells)} \\[3pt]")
    same = ", ".join(rf"{100 * share(by):.0f}\% ({name})" for name, by in columns.items())
    text = r">{\raggedright\arraybackslash}X" * len(columns)
    return [
        r"\begin{tcolorbox}[colback=white,colframe=black!35,boxrule=0.4pt,arc=2pt,left=4pt,right=4pt,top=3pt,"
        r"bottom=3pt,fontupper=\footnotesize,width=\textwidth]",
        rf"\textbf{{Seed {number}}} ({key[0]}). Identical replies across manners: {same}.\par\smallskip",
        rf"\textit{{Patient:}} {tex(said)}\par",
        rf"\textit{{Clinician:}} {tex(item['line_' + key[1]])}\par\smallskip",
        rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}p{{1.75cm}}{text}@{{}}}}",
        " & " + " & ".join(rf"\textbf{{{name}}}" for name in columns) + r" \\[2pt]",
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
        columns = {"Untrained": base[key], "Vanilla GRPO": after[key], "Sum": blocks(f"{SUM}-{seed}")[key]}
        print(seed, key, value, {name: round(share(by), 3) for name, by in columns.items()})
        out += box(number, key, columns, items[key[0]])
    write(
        "voice_examples",
        [
            r"\begin{figure*}[p]",
            r"\centering",
            *out,
            r"\caption{Four 4B patients who share a case and differ only in their manner, before training, after "
            r"Vanilla GRPO and with the sum of two updates. For each seed we show the clinician line with the median "
            r"share of identical replies after Vanilla GRPO, so the examples are neither its best nor its worst "
            r"ones. Each cell holds the most frequent of eight replies, verbatim, with its count. All cases are "
            r"synthetic.}\label{fig:examples}",
            r"\end{figure*}",
        ],
    )


if __name__ == "__main__":
    main()
