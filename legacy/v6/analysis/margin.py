"""How much of the voice can a policy have lost? Paired changes of manner recognition on the test set.

A policy that keeps the voice by our criterion shows no detected loss. The interval says more: if its lower end is above
minus three points, the loss that the rule for a remedy tolerates (``analysis.verdict``) is excluded. We added this
reading on 2026-12-30, after a review, on stored readings only.

    $OCD_PY -m analysis.margin           # both sizes, writes the table
"""

from patientrsi.protocol import SEEDS

from .acl_figures import OUTPUT
from .acl_stats import paired
from .cross import EIGHT, FOUR, OLD, load
from .verdict import MAX_MANNER

TABLE = OUTPUT.parent / "tables" / "margin.tex"
ROWS = {
    "4B": [
        ("SFT", OLD, "sft"),
        ("DPO", OLD, "dpo"),
        ("Vanilla GRPO", OLD, "vanilla"),
        (r"\quad + KL penalty", f"{FOUR}-kl", "kl05"),
        ("Identity reward", f"{FOUR}-sum", "balanced"),
        ("Sum of two updates", f"{FOUR}-sum", "sum50_75"),
    ],
    "8B": [
        ("SFT", EIGHT, "sft"),
        ("DPO", EIGHT, "dpo"),
        ("Vanilla GRPO", EIGHT, "vanilla"),
        (r"\quad + KL penalty", f"{EIGHT}-kl", "kl05"),
        (r"Identity reward\rlap{$^\ddagger$}", f"{EIGHT}-spoken", "balanced"),
        (r"Sum of two updates\rlap{$^\ddagger$}", f"{EIGHT}-spoken", "sum50_75"),
    ],
}
BASE = {"4B": (OLD, "base"), "8B": (EIGHT, "base")}


def change(got, base):
    """All seeds together, then each seed, as (difference, interval) in points."""
    parts = [got, *([g] for g in got)]
    found = [paired(p, [base] * len(p)) for p in parts]
    return [(100 * d["delta"], [100 * x for x in d["ci"]]) for d in found]


def excluded(interval, margin=MAX_MANNER):
    """Whether the interval rules out a loss of more than the margin."""
    return interval[0] > -100 * margin


def collect(size, read=load):
    base = read(*BASE[size], "test")["manner_by"]
    out = {}
    for label, run, kind in ROWS[size]:
        found = [read(run, f"{kind}-{s}", "test") for s in SEEDS]
        found = [x["manner_by"] for x in found if x and "manner_by" in x]
        if found:
            out[label] = change(found, base)
    return out


def signed(x):
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}"


def cell(value, interval):
    low, high = map(signed, interval)
    text = rf"\underline{{{signed(value)}}}" if excluded(interval) else signed(value)
    return f"${text}$ $[{low},{high}]$"


def table(found):
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Change of manner recognition by Qwen3-14B against the untrained patient, on 240 test cases in "
        r"points, with 95\% intervals over patients. Underlined: the interval excludes a loss of more than three "
        r"points, the most that our rule for a remedy allows. $\ddagger$: spoken words alone.}\label{tab:margin}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"\textbf{Policy} & All seeds & Seed 1 & Seed 2 & Seed 3 \\",
    ]
    for size, rows in found.items():
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{Qwen3-{size}}}}} \\"]
        for label, values in rows.items():
            cells = [cell(*v) for v in values] + ["--"] * (1 + len(SEEDS) - len(values))
            lines.append(" & ".join([label, *cells]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]) + "\n"


def main():
    found = {size: collect(size) for size in ROWS}
    for size, rows in found.items():
        for label, values in rows.items():
            print(f"{size} {label:34s}", *(f"{d:+.1f} [{a:+.1f}, {b:+.1f}]" for d, (a, b) in values))
    TABLE.write_text(table(found))


if __name__ == "__main__":
    main()
