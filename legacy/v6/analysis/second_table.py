"""Does the gain in DA depend on the reader? gpt-oss-20b against Qwen3-14B on the same development replies, as a table.

Reads the summaries that ``second_reaction`` stored. It gave no reward at 4B, so only that size is shown.

    $OCD_PY -m analysis.second_table
"""

from statistics import mean

from ocd_bench.store import read_json
from patientrsi.protocol import SEEDS
from patientrsi.traits import folder

from .acl_stats import paired
from .acl_tables import write
from .cross import FOUR, OLD, load
from .new_seeds import NEW

ROWS = [
    ("Untrained", [(OLD, "base")]),
    ("SFT", [(OLD, f"sft-{s}") for s in SEEDS]),
    ("DPO", [(OLD, f"dpo-{s}") for s in SEEDS]),
    ("Vanilla GRPO", [*((OLD, f"vanilla-{s}") for s in SEEDS), *((FOUR, f"vanilla-{s}") for s in NEW)]),
    (r"\quad + KL penalty", [(FOUR, f"kl05-{s}") for s in SEEDS]),
    ("Sum of updates", [(FOUR, f"sum50_75-{s}") for s in SEEDS]),
    (r"\Paired{}", [(OLD, f"anchor-{s}") for s in SEEDS]),
]


def second(run, name):
    path = folder(run, "dev", name) / "reactions-O20-summary.json"
    return read_json(path) if path.is_file() else None


def cells(first, other, base, plain):
    """Mean DA with each reader, and the gain with gpt-oss-20b over the untrained patient with its patient interval."""
    d = None if plain else paired(other, [base] * len(other))
    gain = "" if plain else f"${100 * d['delta']:+.1f}$\\,$[{100 * d['ci'][0]:+.1f},{100 * d['ci'][1]:+.1f}]$"
    da = mean(mean(x.values()) for x in other)
    return rf"{len(first)} & ${100 * mean(first):.1f}$ & ${100 * da:.1f}$ & {gain} \\"


def main():
    base = second(OLD, "base")["per_patient"]
    lines, macro, unread = [], [], ""
    for label, names in ROWS:
        found = [(load(run, n, "dev")["DA"], x["per_patient"]) for run, n in names if (x := second(run, n))]
        if not found:
            continue
        first, other = zip(*found, strict=True)
        lines.append(f"{label} & " + cells(first, list(other), base, label == "Untrained"))
        if len(found) < len(names):
            unread += rf" gpt-oss-20b has read {len(found)} of the {len(names)} runs of {label}."
        print(lines[-1])
        if label == "Vanilla GRPO":
            values = [100 * mean(x.values()) for x in other]
            macro = [
                rf"\newcommand{{\secondlow}}{{{min(values):.1f}}}",
                rf"\newcommand{{\secondhigh}}{{{max(values):.1f}}}",
            ]
    macro.append(rf"\newcommand{{\secondbase}}{{{100 * mean(base.values()):.1f}}}")
    write("second_values", macro)
    write(
        "second",
        [
            r"\begin{table}[t]",
            r"\caption{Does the gain in DA depend on the reader? 4B patients on 60 development cases (\%), read by "
            r"Qwen3-14B and gpt-oss-20b. The latter gave no reward to these policies. Gain is its "
            r"difference to the untrained patient, with 95\% intervals over patients."
            + unread
            + r"}\label{tab:second}",
            r"\centering\footnotesize\setlength{\tabcolsep}{1.2pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
            r"\toprule",
            r"\textbf{Method} & Runs & Qwen3 & gpt-oss & Gain \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ],
    )
    print(*macro, sep="\n")


if __name__ == "__main__":
    main()
