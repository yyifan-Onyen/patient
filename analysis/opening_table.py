"""Appendix table: how fixed the openings are, and whether the manners differ after them.

It reads what ``analysis.openings`` and ``analysis.after_opening`` stored for the test replies. A run without both
readings is left out.

    $OCD_PY -m analysis.opening_table
"""

import argparse
import json

from patientrsi.protocol import SEEDS

from .acl_tables import write
from .after_opening import SKIP, WORDS
from .cross import EIGHT, FOUR, OLD, RUNS

METHODS = (("SFT", "sft"), ("DPO", "dpo"), ("Vanilla GRPO", "vanilla"), (r"\Paired{}", "anchor"))
GROUPS = ((r"\textit{Qwen3-4B}", OLD, FOUR), (r"\textit{Qwen3-8B}", EIGHT, EIGHT))


def stored(home, kind, run, name):
    path = RUNS / home / "classifier" / f"test-{kind}-{run}-{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def signed(x):
    return f"{x:+.1f}".replace("+", "") if x == 0 else f"{x:+.1f}"


def row(label, seed, fixed, after=None):
    cells = [label, seed, f"${fixed['yes_no']:.1f}$", f"${fixed['common']:.1f}$"]
    if after:
        low, high = after["ci"]
        cells += [f"${after['base']:.1f}$", f"${after['run']:.1f}$", f"${signed(after['delta'])}$"]
        cells += [f"$[{signed(low)},{signed(high)}]$", f"{100 * after['draws'] / after['of']:.0f}"]
    else:
        cells += [""] * 5
    return " & ".join(cells) + r" \\"


def body(read=stored):
    out = []
    for title, run, home in GROUPS:
        base = read(home, "openings", run, "base")
        if not base:
            continue
        out += [r"\midrule"] * bool(out) + [rf"\multicolumn{{9}}{{@{{}}l}}{{{title}}} \\", row("Untrained", "", base)]
        for label, method in METHODS:
            shown = label
            for n, seed in enumerate(SEEDS, 1):
                name = f"{method}-{seed}"
                fixed, after = (read(home, kind, run, name) for kind in ("openings", "after-opening"))
                if fixed and after:
                    out.append(row(shown, str(n), fixed, after))
                    shown = ""
    return out


def table(rows):
    return [
        r"\begin{table*}[t]",
        r"\caption{Fixed openings, and the manner after them (\%, 240 test patients). Yes/No is the share of "
        r"replies that open with either word. Same start is the share with the most common first three words of "
        r"their reaction and clinician line, averaged over the twelve combinations. The other columns repeat the "
        rf"classifier of Table~\ref{{tab:classifier}} on words {SKIP + 1} to {SKIP + WORDS} alone. A draw counts only "
        rf"if the untrained and the trained model both say at least {SKIP + WORDS} words there, so both columns cover "
        r"the same questions and lengths. Kept is the share of draws that count. It differs between rows, and "
        r"so does the untrained value. We added this check after seeing the results.}\label{tab:opening}",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{\textbf{Openings}} & \multicolumn{5}{c}{\textbf{After the opening}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-9}",
        r"\textbf{Method} & \textbf{Seed} & Yes/No & Same start & Untrained & Trained & Diff. & 95\% CI & Kept \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def loss(read=stored):
    """Smallest and largest loss after the opening over the GRPO runs, as a macro. Refuses if one run lost nothing."""
    found = [
        read(home, "after-opening", run, f"{method}-{seed}")
        for _, run, home in GROUPS
        for method in ("vanilla", "anchor")
        for seed in SEEDS
    ]
    drops = [-x["delta"] for x in found if x]
    if any(x["ci"][1] >= 0 for x in found if x):
        raise ValueError("The text says that every GRPO run loses the manner after the opening")
    return [rf"\newcommand{{\openloss}}{{{min(drops):.1f} to {max(drops):.1f}}}"]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = body()
    print(*rows, sep="\n")
    write("opening", table(rows))
    write("opening_values", loss())


if __name__ == "__main__":
    main()
