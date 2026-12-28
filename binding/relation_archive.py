"""Summarize the authors' public query-independent retention records.

No model generation. We rejoin all public outcomes by identifier, including
the dual recovery denominator where a single response is insufficient.
"""

from . import relation_table as table
from . import relation_verify as grade
from . import retention as data
from . import retention_lock as plan
from .freeze import commit, hashof

NAMES = {
    "text": "List text",
    "cached_text": "Cached text",
    "carry": "CarryKV",
    "snapkv_head_noS": "SnapKV, prompt",
    "snapkv_head": "SnapKV, last 32",
    "snapkv_head_fullS": "SnapKV, all",
    "h2o_head": "H2O",
    "sink_recent": "Initial and recent",
    "global_attn": "Global attention",
    "mapping_text": "Explicit mapping",
    "full": "Full history",
}
LABELS = ((4, "B", "4B on B"), (4, "nat", "4B on NatRel"), (8, "B", "8B on B"), (8, "nat", "8B on NatRel"))


def recompute(b, s, pairs):
    bank, methods = grade.official(b, s)
    expected = set(NAMES) - (
        {"global_attn", "sink_recent"} if s == "B" else {"h2o_head", "cached_text", "mapping_text"}
    )
    if b == 8:
        expected.discard("h2o_head")
    assert set(methods) == expected
    results = {}
    joint = grade.reference(b, s, pairs)
    for m in methods:
        columns = []
        for pair in pairs:
            left = {}
            for branch in data.BRANCHES:
                used = set()
                for query in pair[branch]["questions"]:
                    key = query["fact_id"]
                    old = bank[pair["id"], branch, query["id"]][m]
                    gold, changed, correct = old
                    assert gold == query["gold"] and key not in used
                    used.add(key)
                    left.setdefault(key, []).append((changed, gold, correct))
                assert len(used) == 4
            n = {True: 0, False: 0}
            cnt = {True: 0, False: 0}
            for (t, x, a), (u, y, c) in left.values():
                assert t == u == (x != y)
                cnt[t] += 1
                n[t] += int(a and c)
            assert cnt == {True: 2, False: 2}
            columns.append([n[True], n[False], int(sum(n.values()) == 4)])
        stats = grade.summarize(joint[m])
        for j, k in enumerate(("changed", "same", "complete")):
            den = len(pairs) * (1 if j == 2 else 2)
            assert abs(sum(x[j] for x in columns) / den - stats[k]) < 1e-10
        results[m] = dict(inputs=hashof(joint[m].tolist()), summary=stats)
    return results


def paper(z):
    lines = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{12}{r}@{}}\toprule",
        table.latex_row([""] + [rf"\multicolumn{{3}}{{c}}{{{k}}}" for b, s, k in LABELS]),
        "".join(rf"\cmidrule(lr){{{i}-{i + 2}}}" for i in range(2, 13, 3)),
        table.latex_row(["Archive", *(["Both", "Keep", "All"] * 4)]),
        r"\midrule",
    ]
    for method, title in NAMES.items():
        if method in ("carry", "mapping_text"):
            lines.append(r"\addlinespace[3pt]")
        row = [title]
        for b, s, _ in LABELS:
            q = z[f"{b}/{s}"].get(method)
            row.extend((f"{100 * q['summary'][k]:.2f}" if q else "---") for k in ("changed", "same", "complete"))
        lines.append(table.latex_row(row))
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"""\caption{Recomputed from the public records of \citet{yoon2026same}. Both and Keep require
correct answers in both histories for changed and unchanged questions, respectively. All requires
all eight answers. Entries are percentages. A dash denotes an absent condition.
SnapKV scores history positions using the last 32 prompt tokens, the last 32 list tokens or all
list tokens. Full history retains the original text. No selection method in this table sees a query
when writing the memory.}
\label{tab:archive-comparison}\end{table*}""",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    info = {f"{b}/{part}": recompute(b, part, data.rows(part)) for b, part, _ in LABELS}
    source = dict(master=plan.check(), version=data.REV, script=data.identity(__file__), records=info)
    key = hashof(source)
    commit(data.HERE / "analysis" / "archive" / f"{key}.json", source)
    (table.PAPER / "memory-archive.tex").write_text(paper(info))
    print(key)
