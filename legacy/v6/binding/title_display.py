"""Display a paired change of a plan and all results of the name diagnostic."""

from pathlib import Path

from . import title_margin as margin
from . import title_verify as v
from .assessment import identity
from .freeze import hashof, load

DATA = "cca1e32f1d7fbb2d15d5ade02b28e2faf11dc7f143f113ffcfa2fd1827cd7218"
AUDIT = "dfff41b835ae105a474cf50ae0aab4804cfce0eed2e25ffd066c90e32d706410"
SPACE = "d340e320c7ab766f2f4f7d89369029820f6570cd2b983e7702c6cdb0416dcbe5"
PAPER = Path("docs/paper/binding")
LABELS = {
    "First": "First title",
    "Last": "Last title",
    "Any": "Any title",
    "Calendar lexicon": "Calendar titles",
    "Self report": "Self-report",
    "Calendar": "Calendar",
    "Visible": "Calendar if present",
    "Collision": "Merged titles",
    "With calendar": "Merged, use calendar",
    v.r.SAME: "Same dates",
    v.r.TOTALS: "Totals",
    v.r.DS: "DSNBF",
    v.r.GRID: "Grid",
}


def verify():
    stamp = v.lock.verify()
    sig = v.lock.sealed()
    raw = load(v.stats.RESULT / (DATA + ".json"))
    checked = load(v.AUDIT / (AUDIT + ".json"))
    extra = load(v.r.HOME / "diagnostics" / (SPACE + ".json"))
    assert hashof(raw) == DATA and hashof(checked) == AUDIT and hashof(extra) == SPACE
    assert extra["code"] == identity(margin.__file__) and checked["code"] == identity(v.__file__)
    assert raw["stamp"] == checked["study"] == extra["study"] == stamp and raw["predictions"] == sig
    assert set(LABELS) == set(v.r.ARMS)
    assert raw["old"]["methods"]["First"] == checked["release"]["hits"] == [480, 480]
    assert raw["counts"] == dict(valid=11496, exact=7139, encoded=7139)
    assert hashof([load(v.stats.path(i)) for i in range(v.e.BATCHES)]) == raw["observations"]
    assert hashof([load(v.AUDIT / f"verified-{i}.json") for i in range(v.e.BATCHES)]) == checked["reports"]
    assert (
        set(checked["categories"]) == set(checked["release"]["categories"]) == {"selected/1", "excluded/0", "silence/0"}
    )
    assert [extra["values"][k]["mismatches"] for k in v.d.SEEDS] == [20, 15, 17, 15]
    return raw


def example():
    record = v.r.record(0, v.lock.verify())
    scores = load(v.stats.path(0))
    index = next(
        j for j, (p, q) in enumerate(scores["labels"]) if p[0] != q[0] and record["inputs"]["checks"][j]["same_grid"]
    )
    assert index == 22
    person = v.d.resources().ids["test"][index]
    group = v.e.sim.generate_personas(seed=v.e.seed(0), per_difficulty=160)[0]
    profile = next(h for h in group if h["id"] == person)
    actual, data = v.e.old.one(profile, *v.e.streams()[index])
    _, pair, slot = v.e.change(data, index)
    assert slot == (23, 26) and pair[0][1] == pair[1][1]
    planned = ([17, 19, 20, 21, 22, 24, 28, 30], [17, 19, 20, 21, 22, 27, 28, 30])
    for j, (text, _) in enumerate(pair):
        page = v.r.c.parse(text)
        chosen = [i + 1 for i in range(16, 30) if page.planned[i]]
        hits = [u for u in chosen if actual[u - 1]["social"]["activities"]]
        assert chosen == planned[j] and hits == ([21] if j == 0 else [21, 27])
        assert page.reports[23] == ("called a friend",)
        assert page.reports[26] == ("coffee with a colleague",)
    active = {k + 1 for k, a in enumerate(actual) if k >= 16 and a["social"]["activities"]}
    assert active == {18, 21, 23, 25, 27}
    return hashof(pair), planned, active


def table(doc):
    z = doc["new"]["methods"]
    head = z["First"]
    assert [head[k]["n"] for k in v.stats.COMPONENTS] == [23040, 3402, 19590, 751, 1206, 2651, 22992]
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}\toprule",
        r"&\multicolumn{2}{c}{Released} & \multicolumn{3}{c}{New diaries} &\multicolumn{3}{c}{Answer changes}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r"Reader & C2 & F1 & One & Keep & Both & All & Same row & Same grid\\",
        r"Denominator & 480 & 480 & 23,040 & 19,590 & 22,992 & 3,402 & 1,206 & 751\\\midrule",
    ]
    order = (
        "First",
        "Calendar lexicon",
        "Any",
        "Last",
        "Self report",
        "Calendar",
        "Visible",
        v.r.SAME,
        v.r.TOTALS,
        v.r.DS,
        v.r.GRID,
        "Collision",
        "With calendar",
    )
    for i, method in enumerate(order):
        if i in (2, 4, 7, 9, 11):
            lines.append(r"\addlinespace[.4em]")
        cells = [LABELS[method], *(str(n) for n in doc["old"]["methods"][method])]
        for key in ("unmodified", "retain", "all-pairs", "switch", "same-row", "same-votes"):
            a = z[method][key]
            assert a["n"] == head[key]["n"] and a["hits"] == sum(q[0] for q in a["by_question"])
            cells.append(f"{a['percentage']:.2f}")
        lines.append(" & ".join(cells) + r"\\")
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Social plans. The first two columns count correct answers in the four published releases. "
            r"All other scores are percentages on new people. One uses each original month. "
            r"Paired scores require both answers to be correct on unchanged targets (Keep), all eligible pairs (Both), "
            r"or changed targets. The last two restrict changes to identical votes for the question or diary. "
            r"The final rows use altered activity names and the original answers.}",
            r"\label{tab:dates-shift}\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def picture():
    case, plans, activity = example()
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=.966cm,y=1cm,line cap=round,font=\sffamily\small,text=ink]",
    ]

    def txt(x, y, label, opt="anchor=west"):
        lines.append(rf"\node[inner sep=.1pt,{opt}] at ({x:.3f},{y:.3f}) {{{label}}};")

    def stroke(x, y, end, z, color):
        lines.append(rf"\draw[{color}] ({x},{y}) -- ({end},{z});")

    txt(0, 4.2, "A   One plan moves to another day", "anchor=west,font=\\sffamily\\small\\bfseries")
    txt(9.73, 4.2, "B   What the reports say", "anchor=west,font=\\sffamily\\small\\bfseries")
    stroke(0, 3.91, 9.10, 3.91, "ink")
    stroke(9.73, 3.91, 16.12, 3.91, "ink")
    for j, v0 in enumerate(("Plan 1", "Plan 2", "Event")):
        txt(0.01, 2.85 - 0.61 * j, v0)
    txt(0, 3.47, "Day", "anchor=west,font=\\sffamily\\footnotesize")
    for i in range(17, 31):
        x = 1.61 + 0.56 * (i - 17)
        key = i in (24, 27)
        if key:
            lines.append(rf"\fill[ochre!11] ({x - 0.245},1.34) rectangle ({x + 0.245},3.71);")
        txt(
            x,
            3.47,
            str(i),
            "font=\\sffamily\\bfseries\\footnotesize,text=ochre" if key else "font=\\sffamily\\footnotesize",
        )
        for k, days in enumerate(plans):
            y = 2.85 - 0.61 * k
            color = "ochre" if key else "ink"
            style = f"fill={color},draw={color}" if i in days else "draw=ink!40,fill=white"
            lines.append(rf"\draw[{style},line width=.65pt] ({x - 0.135},{y - 0.13}) rectangle ++(.27,.26);")
        if i in activity:
            lines.append(rf"\fill[teal] ({x},1.63) circle[radius=.146cm];")
        else:
            lines.append(rf"\fill[ink!28] ({x},1.63) circle[radius=.035cm];")
    txt(0.01, 0.88, "Plan 1", r"anchor=west,font=\sffamily\footnotesize\bfseries")
    txt(1.54, 0.88, r"1 of 8 realized", r"anchor=west,font=\sffamily\footnotesize")
    txt(4.79, 0.88, "Plan 2", r"anchor=west,font=\sffamily\footnotesize\bfseries")
    txt(6.32, 0.88, r"2 of 8 realized", r"anchor=west,font=\sffamily\footnotesize")
    txt(9.73, 3.38, "Day 24", r"anchor=west,font=\sffamily\footnotesize\bfseries,text=ochre")
    txt(11.25, 3.38, "Called a friend")
    txt(11.25, 2.92, "Only added as noise", r"anchor=west,font=\sffamily\footnotesize")
    txt(9.73, 2.27, "Day 27", r"anchor=west,font=\sffamily\footnotesize\bfseries,text=ochre")
    txt(11.25, 2.27, "Coffee with a colleague")
    txt(11.25, 1.81, "Recorded activity", r"anchor=west,font=\sffamily\footnotesize,text=teal")
    stroke(9.73, 1.37, 16.12, 1.37, "ink!32")
    txt(9.73, 0.88, "All 90 vote entries stay the same.", r"anchor=west,font=\sffamily\footnotesize\bfseries")
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{How often did a social plan coincide with an activity? Filled squares mark intended days. "
            r"Large circles mark days with an event in the simulator. Moving one plan changes the answer from below "
            r"25\% to the 25--50\% bin. This is the first such change in batch 1 with all votes fixed. "
            r"Other reports, including the two quoted here, remain fixed.}",
            r"\label{fig:dates-shift}\end{figure*}",
        ]
    )
    print("Paired example", case)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    doc = verify()
    for name, text in (("days-change", picture()), ("days-table", table(doc))):
        (PAPER / (name + ".tex")).write_text(text)
        print(name, hashof(text))
