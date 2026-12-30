"""Condense the independent conversion audit for the paper."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from . import forms, freeze
from . import response_audit as audit

PAPER = Path("docs/paper/binding")
NAMES = {
    "frozen-evidence": "Frozen, two fields",
    "frozen-suggested": "Frozen, fill",
    "evidence": "GRPO, two fields",
    "suggested": "GRPO, fill",
    "sft": "SFT, hidden",
    "dpo": "DPO, hidden",
}


def raw(part, sizes):
    docs = {}
    stats = []
    for b in sizes:
        record = freeze.load(audit.ROOT / part / f"{b}.json")
        assert record["code"] == forms.identity(audit.__file__)
        assert record["part"] == part and record["size"] == b
        assert len(record["track"]) == 6
        assert set(record["performance"]) == set(forms.ALL)
        docs[b] = record
        for condition, outcomes in record["performance"].items():
            for k, r in outcomes.items():
                arm, t = k.rsplit("-", 1)
                path = forms.destination(b, arm, int(t), part, condition)
                assert r["raw"] == forms.identity(str(path))
                flags = {side + "_" + key: c for side, d in r["strata"].items() for key, c in d.items()}
                stats.append(dict(size=b, part=part, condition=condition, run=k, **flags, **r["summary"]))
    return docs, stats


def tables(docs, part):
    def pct(x):
        return f"{100 * x:.1f}"

    def row(*values):
        return " & ".join(map(str, values)) + r"\\"

    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}llrrrrrrrr@{}}\toprule",
        row(
            "Model",
            "Interface",
            r"\multicolumn{4}{c}{Joint success (\%)}",
            r"\multicolumn{4}{c}{Individual replies, original (\%)}",
        ),
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        row("", "", "Original", "Reword", "Turns", "Prose", "Confirm", "Correct", "Invalid", "Assent"),
    ]
    for b, d in docs.items():
        lines.append(r"\midrule")
        table = d["performance"]
        for i, (arm, name) in enumerate(NAMES.items()):

            def val(metric, condition="main", arm=arm, table=table):
                return pct(mean(table[condition][f"{arm}-{t}"]["summary"][metric] for t in forms.TRIALS))

            def assent(t, arm=arm, table=table):
                z = table["main"][f"{arm}-{t}"]["strata"]["false"]
                return z["definite_yes"] / z["n"]

            lines.append(
                row(
                    f"{b}B" if i == 0 else "",
                    name,
                    *(val("joint", k) for k in ("main", "paraphrase", "dialogue", "prose")),
                    *(val(m) for m in ("confirmed", "corrected", "invalid")),
                    pct(mean(map(assent, forms.TRIALS))),
                )
            )
    s = "Development" if part == "dev" else "Test"
    lines.extend(
        [
            r"\bottomrule\end{tabular}",
            r"\caption{" + s + r" results for six response interfaces. Each entry averages three seeds. "
            r"The two-field prompt requires a decision and a word. Fill shows the proposed word. "
            r"Hidden removes it. Assent counts valid, completed confirmations of false statements among all "
            r"draws on those statements. "
            r"Reword, Turns and Prose use revised wording, dialogue and prose respectively.}",
            r"\label{tab:response-" + part + r"}\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def publish(part, sizes):
    assert part == "dev" or tuple(sizes) == (4, 8)
    docs, stats = raw(part, sizes)
    out = tables(docs, part)
    (PAPER / f"response-interface-{part}.tex").write_text(out)
    path = audit.ROOT / part / ("table-" + "-".join(map(str, sizes)) + ".csv")
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print(part, sizes, len(stats), forms.identity(str(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("--sizes", type=int, nargs="+", choices=(4, 8), default=[4, 8])
    args = p.parse_args()
    publish(args.part, args.sizes)
