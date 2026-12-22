"""Paper-style tables for analysis.performance: grouped, indented rows, a two-level header and the best / second-best
value of each column marked as in the ACL template of virtual_clinic/paper (\\hlfirst / \\hlsecond colour boxes).

``html`` renders for Markdown (bold + dark box = best, underline + light box = second); ``latex`` renders a
booktabs ``table*`` that needs \\usepackage{booktabs, multirow, xcolor} and the two \\hl macros of that template.
"""

import re
from dataclasses import dataclass, field

FIRST, SECOND = "#CFE2FF", "#E8F1FF"  # the template's \hlfirst / \hlsecond colours
NUMBER = re.compile(r"^[+-]?\d[\d.,]*$")
# Escape text specials first, then insert math (whose "_" must stay unescaped).
TEX = [("_", r"\_"), ("#", r"\#"), ("%", r"\%"), ("θ0", r"$\theta_0$"), ("θ", r"$\theta$"), ("Ψ", r"$\Psi$")]
TEX += [("≥", r"$\geq$"), ("<", r"$<$"), ("–", "--"), ("—", "--"), ("↑", r"$\uparrow$"), ("↓", r"$\downarrow$")]


@dataclass
class Cell:
    text: str = "—"
    sub: str = ""  # subscript: "±1.0" or "[23.3, 28.4]"
    value: float | None = None  # ranked value (already rounded as displayed)
    rank: int = 0  # 1 best, 2 second best


@dataclass
class Row:
    label: str
    cells: list[Cell]
    bold: bool = False


@dataclass
class Table:
    number: int
    caption: str
    header: list[tuple[str, list[str]]]  # (column-group name, or "" for a lone column; column names)
    groups: list[tuple[str, list[Row]]]  # (row-group title, or "" for none; rows)
    directions: list[int] = field(default_factory=list)  # per column: 1 higher is better, -1 lower, 0 not ranked
    first: str = "Method"
    notes: str = ""


def rank(table: Table) -> Table:
    rows = [r for _, rs in table.groups for r in rs]
    for j, direction in enumerate(table.directions):
        if not direction:
            continue
        values = sorted({r.cells[j].value for r in rows if r.cells[j].value is not None}, reverse=direction > 0)
        for r in rows:
            v = r.cells[j].value
            if v is not None and values:
                r.cells[j].rank = 1 if v == values[0] else 2 if len(values) > 1 and v == values[1] else 0
    return table


def columns(table: Table) -> int:
    return 1 + sum(len(cols) for _, cols in table.header)


def html_cell(c: Cell) -> str:
    body = c.text + (f"<sub>{c.sub}</sub>" if c.sub else "")
    if c.rank in (1, 2):
        tag, background = ("b", FIRST) if c.rank == 1 else ("u", SECOND)
        # Pair the light paper highlights with dark text even in dark Markdown themes.
        return f'<{tag} style="background-color:{background};color:#102A43">{body}</{tag}>'
    return body


def html(table: Table) -> list[str]:
    two = any(name for name, _ in table.header)
    span = ' rowspan="2"' if two else ""
    top, second = [f'<th{span} align="left">{table.first}</th>'], []
    for name, cols in table.header:
        if name:
            top.append(f'<th colspan="{len(cols)}">{name}</th>')
            second += [f"<th>{c}</th>" for c in cols]
        else:
            top += [f"<th{span}>{c}</th>" for c in cols]
    lines = [f"**Table {table.number}.** {table.caption}", "", "<table>", "<thead>", "<tr>" + "".join(top) + "</tr>"]
    if two:
        lines.append("<tr>" + "".join(second) + "</tr>")
    lines += ["</thead>", "<tbody>"]
    for title, rows in table.groups:
        if title:
            lines.append(f'<tr><td colspan="{columns(table)}"><i>{title}</i></td></tr>')
        for r in rows:
            label = f"<b>{r.label}</b>" if r.bold else r.label
            cells = "".join(f'<td align="center">{html_cell(c)}</td>' for c in r.cells)
            lines.append(f"<tr><td>{'&emsp;' if title else ''}{label}</td>{cells}</tr>")
    lines += ["</tbody>", "</table>", ""]
    return [*lines, table.notes, ""] if table.notes else lines


def tex(text: str) -> str:
    for a, b in TEX:
        text = text.replace(a, b)
    return text


def tex_cell(c: Cell) -> str:
    if NUMBER.match(c.text):
        sub = c.sub.replace("±", r"\pm ")
        body = f"${c.text}_{{{sub}}}$" if sub else f"${c.text}$"
    else:
        body = tex(c.text)
    return r"\hlfirst{" + body + "}" if c.rank == 1 else r"\hlsecond{" + body + "}" if c.rank == 2 else body


def latex(table: Table, caption: str, label: str) -> list[str]:
    n, two = columns(table), any(name for name, _ in table.header)
    spec = "l" + "|".join("c" * len(cols) for _, cols in table.header)
    top = [rf"\multirow{{2}}{{*}}{{\textbf{{{table.first}}}}}" if two else rf"\textbf{{{table.first}}}"]
    second = [""]
    for i, (name, cols) in enumerate(table.header):
        bar = "|" if i < len(table.header) - 1 else ""
        if name:
            top.append(rf"\multicolumn{{{len(cols)}}}{{c{bar}}}{{\textbf{{{tex(name)}}}}}")
            second += [tex(c) for c in cols]
        else:
            top += [rf"\multirow{{2}}{{*}}{{\textbf{{{tex(c)}}}}}" if two else rf"\textbf{{{tex(c)}}}" for c in cols]
            second += [""] * len(cols)
    out = [
        r"\begin{table*}[t]",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \renewcommand{\arraystretch}{1.0}",
        r"    \centering \footnotesize \setlength{\tabcolsep}{2.5pt}",
        rf"    \begin{{tabular}}{{{spec}}}",
        r"        \toprule",
        "        " + " & ".join(top) + r" \\",
    ]
    if two:
        out.append("        " + " & ".join(second) + r" \\")
    for title, rows in table.groups:
        out.append(r"        \midrule")
        if title:
            out.append(rf"        \multicolumn{{{n}}}{{l}}{{\textit{{{tex(title)}}}}} \\")
        for r in rows:
            label = rf"\textbf{{{tex(r.label)}}}" if r.bold else tex(r.label)
            pad = r"\quad " if title else ""
            out.append(f"        {pad}{label} & " + " & ".join(tex_cell(c) for c in r.cells) + r" \\")
    return [*out, r"        \bottomrule", r"    \end{tabular}", r"\end{table*}", ""]
