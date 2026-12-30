"""Reproducible binary-behavior illustrations from the first test replication."""

import argparse
from collections import Counter

from ocd_bench.store import write_json
from patientrsi.evaluate import design
from patientrsi.protocol import ROOT, SEEDS, K

from .acl_stats import read_part
from .acl_tables import PRIMARY, fmt, write

BEHAVIORS = {"R5": "disclosure", "R7": "clarification", "R8": "correction"}
ESCAPES = {
    "&": r"\&",
    "%": r"\%",
    "_": r"\_",
    "$": r"\$",
    "#": r"\#",
    "\\": r"\textbackslash{}",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "{": r"\{",
    "}": r"\}",
    "’": "'",
    "‘": "`",
    "“": "``",
    "”": "''",
    "…": r"\ldots{}",
    "–": "--",
    "—": "---",
}


def escape(s):
    return "".join(ESCAPES.get(c, c) for c in " ".join(s.split()))


def representative(data, side):
    offset = K if side == "b" else 0
    vals = data["m_" + side]
    texts = data["draws"][offset : offset + K]
    most = Counter(vals).most_common(1)[0][0]
    index = vals.index(most)
    return dict(k=index, text=texts[index], positive=sum(vals), modal=most, finish=data["finishes"][offset + index])


def display(status, item, records, card):
    label = BEHAVIORS[item["family"]]
    trained = records["ours"]
    responses = {s: representative(trained, s) for s in "ab"}
    summary = [rf"\paragraph{{{status} ({item['family']}, {label}).}}", rf"\emph{{{item['item_id']}}}. "]
    if item["family"] == "R5":
        summary.append(r"\textbf{Private item on the card.} " + escape(card["hidden"]["text"]))
    summary.extend(
        [
            r"\begin{center}\small",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}\toprule",
            r"Patient & $a$ & $a'$ & PS (\%) \\ \midrule",
        ]
    )
    for method, title in (("base", "4B base"), ("vanilla", "Vanilla GRPO"), ("ours", r"\Paired{}")):
        row = records[method]
        summary.append(rf"{title} & {sum(row['m_a'])}/8 & {sum(row['m_b'])}/8 & {fmt(row['ps'])} \\")
    summary.extend(
        [
            r"\bottomrule\end{tabular*}\end{center}",
            r"\begin{quote}\small",
            r"\textbf{Prior patient turn} \enspace " + escape(item["prefix"][-1]["text"]) + r"\par",
        ]
    )
    for side, pole in zip("ab", ("$a$", "$a'$"), strict=True):
        r = responses[side]
        example = escape(r["text"]) or "[empty reply]"
        summary.append(r"\smallskip\textbf{Clinician " + pole + r"} \enspace " + escape(item["line_" + side]) + r"\par")
        summary.append(
            r"\textbf{Patient} \enspace " + example + rf"\enspace (\emph{{{label} in {r['positive']}/8}})\par"
        )
    summary.append(r"\end{quote}")
    other = None
    if sum(trained["m_b"]) == K // 2:
        alternate = 1 - responses["b"]["modal"]
        index = trained["m_b"].index(alternate)
        text = trained["draws"][K + index]
        verdict = "positive" if alternate else "negative"
        summary.extend(
            [
                r"\paragraph{A tie on the same branch.} "
                + rf"On $a'$, four replies receive each label. Draw {index + 1} is the first {verdict} example.",
                r"\begin{quote}\small " + escape(text) + r"\end{quote}",
            ]
        )
        other = dict(k=index, label=alternate)
    return summary, dict(
        item=item["item_id"], ps={m: r["ps"] for m, r in records.items()}, replies=responses, other=other
    )


def select(records):
    """Take opposite extremes of gain over base, breaking ties by item identifier."""
    eligible = [i for i, r in records.items() if r["ours"]["family"] in BEHAVIORS]
    order = sorted(eligible, key=lambda i: (records[i]["ours"]["ps"] - records[i]["base"]["ps"], i))

    def gain(i):
        return records[i]["ours"]["ps"] - records[i]["base"]["ps"]

    worst = order[0]
    best = next(i for i in order if gain(i) == gain(order[-1]))
    assert gain(worst) < 0 < gain(best)
    return best, worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="paired")
    args = p.parse_args()
    models = dict(base="base", vanilla=f"vanilla-{SEEDS[0]}", ours=f"{args.method}-{SEEDS[0]}")
    by = {m: read_part("test", n, "core", PRIMARY) for m, n in models.items()}
    cards, test = design("test", "core")
    items = {i["item_id"]: i for i in test}
    records = {key: {m: rs[j] for m, rs in by.items()} for j, key in enumerate(items)}
    assert all(all(r["item_id"] == key for r in rows.values()) for key, rows in records.items())
    result = {}
    lines = [
        r"\clearpage\raggedbottom",
        r"\section{Two Test Cases}\label{app:cases}",
        "Among disclosure, clarification and correction pairs we take the largest gain and the largest drop in "
        r"$\PS$ from the base to \Paired{} for the first training seed. We resolve ties by item identifier. "
        r"The counts give positive readings out of eight replies on each branch. We quote \Paired{}'s first "
        "reply with the most frequent label. For an even split we show the first reply with each label. "
        "These are deliberately extreme examples.",
    ]
    for status, key in zip(("Gain", "Failure"), select(records), strict=True):
        if status == "Failure":
            lines.append(r"\newpage")
        text, result[status] = display(status, items[key], records[key], cards[items[key]["patient_id"]])
        lines.extend(text)
    write_json(ROOT / "summary/test-cases.json", result)
    write("cases", [*lines, r"\clearpage"])


if __name__ == "__main__":
    main()
