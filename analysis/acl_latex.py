"""Shared booktabs layout for the paper. All ranks use the values shown to readers."""

import re
from itertools import groupby

# Each band spans consecutive columns. Columns to their left get a two-row heading.
BANDS = {
    "main_results": [(6, r"Behavior by family (PS $\uparrow$)"), (2, r"Errors $\downarrow$"), (2, "Diversity")],
    "sd": [(6, "Behavior by family (PS)"), (2, "Errors"), (2, "Diversity")],
    "ablations": [(2, r"Errors $\downarrow$"), (2, "Diversity")],
    "wording": [(4, r"DA $\uparrow$"), (2, r"OR $\downarrow$")],
    "action_rates": [(3, "R5 Disclosure"), (3, "R7 Clarification"), (3, "R8 Correction")],
    "extra_rates": [(3, "R1 New facts"), (3, "R4 Emotion"), (3, "R6 Change talk")],
    "patterns": [(5, "R5 Disclosure"), (5, "R7 Clarification"), (5, "R8 Correction")],
    "clarification": [(4, "Plain language"), (2, "R7 score"), (2, "Overall")],
    "replication": [(1, "Dev"), (6, "Test"), (2, "R5"), (2, "R7"), (2, "R8")],
    "stage_times": [(4, "Elapsed time (min)"), (2, "Resources")],
    "k_sensitivity": [(4, r"DA by $K$"), (3, "SD")],
    "instructions": [(4, "Responsiveness"), (2, "Errors"), (3, "Reply statistics")],
    "reuse": [(2, "Reuse"), (3, "Copy by length"), (2, "Openings"), (2, "DA")],
}
# Zero-based columns. A minus sign indicates lower is better. Descriptive columns stay unranked.
RANKS = {
    "main_results": {**dict.fromkeys(range(1, 8), 1), 8: -1, 9: -1, 10: 1, 11: -1},
    "ablations": {1: 1, 2: -1, 3: -1, 4: 1, 5: -1},
    "wording": {1: 1, 2: 1, 3: 1, 6: -1},
}


def method_name(paper):
    """Read the manuscript's display name for use in plots and numerical reports."""
    (manuscript,) = paper.glob("*.tex")
    match = re.search(r"^\\newcommand\{\\Ours\}\{\\mbox\{([^{}]+)\}\}", manuscript.read_text(), re.MULTILINE)
    if not match:
        raise ValueError(rf"Missing plain-text \Ours name in {manuscript}")
    return match[1]


def line(cells):
    return " & ".join(cells) + r" \\"


def headings(name, header):
    labels = list(header)
    if labels[0] == "Patient":
        labels[0] = "Method"
    if name == "ablations":
        labels[2:4] = ["OR", "F"]
    if name == "replication":
        labels[2] = "DA"
    if name == "reuse":
        labels[-2] = "Original"
    bands = BANDS.get(name, [])
    if name == "wording":
        if len(labels) == 5:
            bands = [(3, r"DA $\uparrow$"), (1, r"OR $\downarrow$")]
            labels[-1] = "Para."
        else:
            labels[2] = "Redraw"
    if not bands:
        return [line([rf"\textbf{{{s}}}" for s in labels])]
    left = len(labels) - sum(n for n, _ in bands)
    first = [rf"\multirow{{2}}{{*}}{{\textbf{{{s}}}}}" for s in labels[:left]]
    rules = []
    i = left
    for n, title in bands:
        first.append(rf"\multicolumn{{{n}}}{{c}}{{\textbf{{{title}}}}}")
        rules.append(rf"\cmidrule(lr){{{i + 1}-{i + n}}}")
        i += n
    return [line(first), "".join(rules), line([""] * left + labels[left:])]


def highlights(name, rows):
    """Equal printed means share a rank. Never award ranks to incomplete comparisons."""
    marks = {}
    ranks = RANKS.get(name, {})
    if name == "wording" and len(rows[0]) == 5:
        ranks = {1: 1, 2: 1, 3: 1, 4: -1}
    for col, order in ranks.items():
        if col >= len(rows[0]) or any(r[col] == "--" for r in rows):
            continue
        values = [float(r[col].split("_")[0]) for r in rows]
        best = sorted(set(values), reverse=order > 0)[:2]
        for i, value in enumerate(values):
            if value in best:
                marks[i, col] = ("hlfirst", "hlsecond")[best.index(value)]
    return marks


def cells_for_print(name, rows, columns):
    marks = highlights(name, rows)
    out = []
    for i, row in enumerate(rows):
        cells = list(row)
        for j, (value, align) in enumerate(zip(row, columns, strict=True)):
            if align != "r" or value == "--":
                continue
            cells[j] = f"${value}$"
            if (i, j) in marks:
                cells[j] = rf"\{marks[i, j]}{{{cells[j]}}}"
        out.append(cells)
    return out


def body_lines(name, rows):
    if name in {"stage_times", "replication", "instructions"}:
        for i, (label, group) in enumerate(groupby(rows, key=lambda r: r[0])):
            block = list(group)
            if i:
                yield rf"\cmidrule(l){{2-{len(block[0])}}}"
            for j, r in enumerate(block):
                title = rf"\multirow{{{len(block)}}}{{*}}{{{label}}}" if j == 0 else ""
                yield line([title, *r[1:]])
        return
    for i, r in enumerate(rows):
        label = r[0]
        if i and label == "SFT" and rows[i - 1][0] == "8B base":
            yield r"\midrule"
        if name == "main_results":
            if i == 0 or label == "SFT":
                title = "Prompting" if i == 0 else "Trained from Qwen3-4B"
                yield rf"\multicolumn{{{len(r)}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"
            label = r"\quad " + label
            if r[0] == r"\Ours{}":
                label += " (Ours)"
        if name in {"ablations", "signal"} and label == "Quality rating":
            yield r"\midrule"
        yield line([label, *r[1:]])


def render(name, cap, columns, header, rows, star, space, size, pos):
    env = "table*" if star else "table"
    # Two adjacent appendix tables share one enclosing float, each with its own caption.
    if pos is None:
        begin, end = r"\begin{minipage}[t]{\columnwidth}", r"\end{minipage}"
    else:
        begin, end = rf"\begin{{{env}}}[{pos}]", rf"\end{{{env}}}"
    cells = cells_for_print(name, rows, columns)
    stretch = 1.12 if name == "main_results" else 1.0
    # Align the rules to the column edges, with extra width shared by the inter-column gaps.
    return [
        begin,
        rf"\caption{{{cap}}}\label{{tab:{name}}}",
        rf"\centering\renewcommand{{\arraystretch}}{{{stretch}}}",
        rf"\{size}\setlength{{\tabcolsep}}{{{space}pt}}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns.replace("r", "c") + r"@{}}",
        r"\toprule",
        *headings(name, header),
        r"\midrule",
        *body_lines(name, cells),
        r"\bottomrule",
        r"\end{tabular*}",
        end,
    ]
