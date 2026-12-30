"""Appendix table: what repeating the manner before the reply changes, for both sizes and every seed (development).

A column of a reader appears only if it has read all policies of the table.

    $OCD_PY -m analysis.remind_table
"""

import json
from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_tables import write
from .cross import EIGHT, FOUR, OLD, RUNS, load
from .verdict import classifier, second

SIZES = {"Qwen3-4B": (OLD, FOUR), "Qwen3-8B": (EIGHT, EIGHT)}


def new(run, name):
    """Accuracy for the four new manners, from the summary of the plain prompts or the file of the repeated ones."""
    path = RUNS / run / "unseen" / f"remind-{name}-accuracy.json"
    if path.exists():
        return 100 * mean(json.loads(path.read_text()).values())
    got = json.loads((RUNS / run / "unseen" / "summary.json").read_text())
    return (
        got["Untrained, new"]["mean"]
        if name == "base"
        else got["Vanilla GRPO, new"]["seeds"][SEEDS.index(int(name[-8:]))]
    )


def reaction(run, name):
    path = RUNS / run / "evaluation" / "dev" / name / "core" / "reactions-O20-summary.json"
    return 100 * json.loads(path.read_text())["DA"] if path.exists() else None


def own(key):
    def read(run, name):
        got = load(run, name, "dev")
        return 100 * got[key] if got and got.get(key) is not None else None

    return read


READERS = {
    "Classifier": {"trained": classifier, "new": new},
    "Qwen3-14B": {"manner": own("manner"), "DA": own("DA")},
    "gpt-oss-20b": {"manner": second, "DA": reaction},
}


def collect():
    out = {}
    for size, (plain, noted) in SIZES.items():
        rows = {"Untrained": ("base", f"remindzero-{SEEDS[0]}")}
        rows |= {f"Vanilla GRPO, seed {i + 1}": (f"vanilla-{s}", f"remind-{s}") for i, s in enumerate(SEEDS)}
        out[size] = {
            label: {
                (reader, key): (f(plain, a), f(noted, b)) for reader, part in READERS.items() for key, f in part.items()
            }
            for label, (a, b) in rows.items()
        }
    return out


def table(got):
    rows = [r for size in got.values() for r in size.values()]
    keep = [k for k in rows[0] if all(None not in r[k] for r in rows)]
    groups = {r: [k for k in keep if k[0] == r] for r in READERS}
    groups = {r: ks for r, ks in groups.items() if ks}
    head, rules, at = [], [], 2
    for r, ks in groups.items():
        width = 2 * len(ks)
        head.append(rf"\multicolumn{{{width}}}{{c}}{{\textbf{{{r}}}}}")
        rules.append(rf"\cmidrule(lr){{{at}-{at + width - 1}}}")
        at += width
    names = {"trained": "Trained", "new": "New", "manner": "Manner", "DA": "DA"}
    body = []
    for size, part in got.items():
        body += [r"\midrule", rf"\multicolumn{{{at - 1}}}{{@{{}}l}}{{\textit{{{size}}}}} \\"]
        body += [
            f"{label} & " + " & ".join(f"{x:.1f}" for k in keep for x in r[k]) + r" \\" for label, r in part.items()
        ]
    return [
        r"\begin{table*}[t]",
        r"\caption{The manner repeated right before the reply (\%, 60 development cases, and 24 for the new manners). "
        r"In each pair, the left value is without the sentence and the right value with it. The classifier has a "
        r"chance level of 25\%, and so has the manner read by a model. Trained and New are the manners. No model is "
        r"trained.}\label{tab:remind}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2.4pt}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * (at - 2)}@{{}}}}",
        r"\toprule",
        " & " + " & ".join(head) + r" \\",
        "".join(rules),
        r"\textbf{Policy} & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{names[k]}}}" for _, k in keep) + r" \\",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def main():
    got = collect()
    for size, part in got.items():
        for label, r in part.items():
            show = {f"{a} {b}": tuple(None if x is None else round(x, 1) for x in v) for (a, b), v in r.items()}
            print(size, label, show)
    write("remind", table(got))


if __name__ == "__main__":
    main()
