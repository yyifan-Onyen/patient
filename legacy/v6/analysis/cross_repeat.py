"""Development readings that explain the interventions but select nothing: Qwen3-8B along training, and a repeated run.

``vanilla_branch`` continues Vanilla GRPO from update 75 the way intervention 7 does, with the reward unchanged. A row
without readings is left out, so the caption counts what is there.

    $OCD_PY -m analysis.cross_repeat
"""

import argparse

from patientrsi.protocol import SEEDS

from .acl_tables import write
from .cross import EIGHT, FOUR, OLD, load

COLUMNS = (
    ("DA", r"DA$\uparrow$"), ("joint", r"Joint$\uparrow$"), ("manner", r"Man.$\uparrow$"), ("case", r"Case$\uparrow$"),
    ("F", r"F$\downarrow$"), ("OR", r"OR$\downarrow$"), ("words", "Words"),
)  # fmt: skip
FIRST = SEEDS[0]
GROUPS = (
    (r"\textit{Qwen3-8B, seed 1}", [
        ("Untrained", 0, EIGHT, "base"), ("Profile", 0, EIGHT, "psi"), ("Rules", 0, EIGHT, "rules"),
        ("SFT", None, EIGHT, f"sft-{FIRST}"), ("DPO", None, EIGHT, f"dpo-{FIRST}"),
        *(("Vanilla", n, EIGHT, f"vanilla-{FIRST}@{n}") for n in (50, 75, 100)),
        ("Vanilla", 125, EIGHT, f"vanilla-{FIRST}"), ("Int. 2", 50, EIGHT, f"ranked-{FIRST}@50"),
    ]),
    (r"\textit{Qwen3-4B, seed 1}", [
        ("Untrained", 0, OLD, "base"), *(("Vanilla", n, OLD, f"vanilla-{FIRST}@{n}") for n in (50, 75)),
        ("Vanilla", 125, OLD, f"vanilla-{FIRST}"), ("Repeated", 125, FOUR, f"vanilla_branch-{FIRST}"),
        ("Int. 3", 50, FOUR, f"balanced-{FIRST}@50"), ("Int. 3", 125, FOUR, f"balanced-{FIRST}"),
        *(("Int. 5", n, FOUR, f"gated-{FIRST}@{n}") for n in (50, 75)), ("Int. 6", 50, FOUR, f"gated_own-{FIRST}@50"),
        ("Int. 7", 125, FOUR, f"staged-{FIRST}"),
    ]),
    (r"\textit{Qwen3-4B, seed 2}", [
        ("Vanilla", 75, OLD, f"vanilla-{SEEDS[1]}@75"), ("Vanilla", 125, OLD, f"vanilla-{SEEDS[1]}"),
        ("Repeated", 125, FOUR, f"vanilla_branch-{SEEDS[1]}"), ("Int. 7", 125, FOUR, f"staged-{SEEDS[1]}"),
    ]),
    (r"\textit{Qwen3-4B, seed 3}", [("Vanilla", 125, OLD, f"vanilla-{SEEDS[2]}")]),
)  # fmt: skip


def line(label, update, reading):
    cells = [f"{reading[k]:.1f}" if k == "words" else f"{100 * reading[k]:.1f}" for k, _ in COLUMNS]
    return " & ".join([label, "--" if update is None else str(update), *(f"${c}$" for c in cells)]) + r" \\"


def body(groups, read):
    """Rows of every group that has a complete reading. ``read`` returns None for a missing one."""
    out = []
    for title, runs in groups:
        found = [(label, n, read(run, name)) for label, n, run, name in runs]
        lines = [line(label, n, got) for label, n, got in found if got and all(k in got for k, _ in COLUMNS)]
        if lines:
            out += [r"\midrule"] * bool(out) + [rf"\multicolumn{{{2 + len(COLUMNS)}}}{{@{{}}l}}{{{title}}} \\", *lines]
    return out


def table(rows):
    return [
        r"\begin{table}[t]",
        r"\caption{Interventions and Vanilla GRPO on 60 development cases (\%). Upd.\ counts updates and Int.\ is the "
        r"intervention. We stopped interventions 1 and 4 on training samples without a reading. "
        r"Man.\ and Case are recognition (chance 25\%). Repeated continues Vanilla GRPO from its checkpoint at "
        r"update 75, restarted like intervention 7 but with the reward unchanged."
        r"}\label{tab:repeat}",
        r"\centering\footnotesize\setlength{\tabcolsep}{1.5pt}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * (1 + len(COLUMNS))}@{{}}}}",
        r"\toprule",
        " & ".join([r"\textbf{Run}", "Upd.", *(h for _, h in COLUMNS)]) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = body(GROUPS, lambda run, name: load(run, name, "dev"))
    print(*rows, sep="\n")
    write("repeat", table(rows))


if __name__ == "__main__":
    main()
