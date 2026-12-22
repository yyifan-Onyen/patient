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


def display(status, item, records):
    label = BEHAVIORS[item["family"]]
    trained = records["ours"]
    responses = {s: representative(trained, s) for s in "ab"}
    summary = [
        rf"\paragraph{{{status} ({item['family']}, {label}).}}",
        rf"\emph{{{item['item_id']}}}. "
        rf"The base, Vanilla GRPO and \Ours{{}} give $\PS$ of "
        + ", ".join(fmt(records[m]["ps"]) for m in ("base", "vanilla"))
        + " and "
        + fmt(trained["ps"])
        + r"\%, respectively.",
        r"\begin{quote}\small",
        r"\textbf{Prior patient turn} \enspace " + escape(item["prefix"][-1]["text"]) + r"\par",
    ]
    for side, pole in zip("ab", ("$a$", "$a'$"), strict=True):
        r = responses[side]
        example = escape(r["text"]) or "[empty reply]"
        summary.append(r"\smallskip\textbf{Clinician " + pole + r"} \enspace " + escape(item["line_" + side]) + r"\par")
        summary.append(
            r"\textbf{Patient} \enspace " + example + rf"\enspace (\emph{{{label} in {r['positive']}/8}})\par"
        )
    summary.append(r"\end{quote}")
    return summary, dict(item=item["item_id"], ps={m: r["ps"] for m, r in records.items()}, replies=responses)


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
    items = {i["item_id"]: i for i in design("test", "core")[1]}
    records = {key: {m: rs[j] for m, rs in by.items()} for j, key in enumerate(items)}
    assert all(all(r["item_id"] == key for r in rows.values()) for key, rows in records.items())
    result = {}
    lines = [
        r"\section{Two Test Cases}",
        "Among disclosure, clarification and correction pairs we take the largest gain and the largest drop in "
        r"$\PS$ from the base to \Ours{} for the first training seed. We resolve ties by item identifier. "
        "Each quotation is the first sample with the most frequent binary reading on its branch. "
        "Ties use the first draw. These are deliberately extreme examples.",
    ]
    for status, key in zip(("Gain", "Failure"), select(records), strict=True):
        text, result[status] = display(status, items[key], records[key])
        lines.extend(text)
    write_json(ROOT / "summary/test-cases.json", result)
    write("cases", lines)


if __name__ == "__main__":
    main()
