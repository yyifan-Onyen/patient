"""Development readings of the 4B runs that change the objective and not the prompts, budget or model.

Vanilla GRPO rewards the target reaction. The other rows add a KL term to the untrained model, shuffle the same rewards
inside every group, or reward general quality instead. Each run is judged by the criterion of ``verdict``. Rows average
the finished seeds and say how many there are. A row without a finished run is left out.

    $OCD_PY -m analysis.objectives
"""

from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_stats import paired
from .acl_tables import write
from .cross import EIGHT, FOUR, OLD, load
from .depth import SKIPPED, THIRDS
from .new_seeds import NEW
from .soup import FRESH
from .tether import BETA
from .tradeoff import accuracies, reminded, stored
from .verdict import UNTRAINED, classifier, read

LISTENER = {"listen03": 0.3, "listen1": 1, "listen3": 3}  # as in analysis.listen, which needs torch
ROWS = {
    "Target (Vanilla GRPO)": [*((OLD, f"vanilla-{s}") for s in SEEDS), *((FOUR, f"vanilla-{s}") for s in NEW)],
    r"Target, adapter $\times 0.75$": [(FOUR, f"soft75-{s}") for s in (*SEEDS, *NEW)],
    r"Target, adapter $\times 0.50$": [(FOUR, f"soft50-{s}") for s in (*SEEDS, *NEW)],
    **{
        f"Target, without layers {v.start + 1}--{v.stop}": [(FOUR, f"{k}-{s}") for s in SEEDS]
        for k, v in SKIPPED.items()
    },
    **{rf"Target, KL ${beta}$": [(FOUR, f"{k}-{s}") for s in SEEDS] for k, beta in BETA.items()},
    **{rf"Target, listener ${w}$": [(FOUR, f"{k}-{s}") for s in SEEDS] for k, w in LISTENER.items()},
    "Target, shuffled": [(FOUR, f"shuffled-{s}") for s in SEEDS],
    "SFT on full rewards, round 1": [(FOUR, f"chosen-{s}") for s in SEEDS],
    "SFT on full rewards, round 2": [(FOUR, f"chosen2-{s}") for s in SEEDS],
    "Quality, rubric": [(FOUR, f"rubric-{s}") for s in SEEDS],
    "Target and manner": [(FOUR, f"manner-{s}") for s in SEEDS],
    "Quality, generic": [(FOUR, f"generic-{s}") for s in SEEDS],
}

# The seeds of the 8B runs with a KL penalty, as planned in the experiment record.
PENALIZED = {"kl05": SEEDS, "kl10": SEEDS[:1]}
STOPPED = ("kl01", "kl02", "kl10")

# At 8B, the copies without some layers and the KL penalty.
EIGHT_ROWS = {
    "Target (Vanilla GRPO)": [(EIGHT, f"vanilla-{s}") for s in SEEDS],
    **{
        f"Target, without layers {v.start + 1}--{v.stop}": [(EIGHT, f"{k}-{s}") for s in SEEDS]
        for k, v in THIRDS.items()
    },
    **{rf"Target, KL ${BETA[k]}$": [(EIGHT, f"{k}-{s}") for s in seeds] for k, seeds in PENALIZED.items()},
}

# Sums of runs that did not choose the weights. Their replies to the new manners were not sampled.
OTHERS = "Sum, other runs"

# The table of remedies: where a remedy acts -> its rows. A row appears once all its runs are read, so that no
# lucky first seed stands alone. The exceptions are the KL strengths whose first seed did not call for more: without
# them, the table would hide what was tried. Rows of the group None follow the untrained patient
# without a heading.
BODY = {
    None: {"Vanilla GRPO": ROWS["Target (Vanilla GRPO)"]},
    "In the prompt": {"Manner repeated": [(FOUR, f"remind-{s}") for s in SEEDS]},
    "In the weights": {
        "Half the update": [(FOUR, f"soft50-{s}") for s in SEEDS],
        "Mean with DPO": [(FOUR, f"withdpo-{s}") for s in SEEDS],
        "Sum of two updates": [(FOUR, f"sum50_75-{s}") for s in SEEDS],
        OTHERS: [(FOUR, f"{k}-{s}") for k in FRESH for s in NEW],
    },
    "In the weights and the prompt": {"Sum, manner repeated": [(FOUR, f"remindsum-{s}") for s in SEEDS]},
    "In the training": {
        "Same end repeated": [(FOUR, f"vanilla_branch-{s}") for s in SEEDS[:2]],
        **{
            rf"KL, $\lambda={weight}$": [(FOUR, f"{k}-{s}") for s in SEEDS]
            for k, weight in BETA.items()
        },
        "Manner in reward": [(FOUR, f"manner-{s}") for s in SEEDS],
        "Identity reward": [(FOUR, f"balanced-{s}") for s in SEEDS],
        "Intervention 7": [(FOUR, f"staged-{s}") for s in SEEDS[:2]],
    },
}

EIGHT_BODY = {
    None: {
        label: [(EIGHT, f"{kind}-{s}") for s in SEEDS]
        for label, kind in (
            ("Vanilla GRPO", "vanilla"),
            ("Manner repeated", "remind"),
            ("Sum of two updates", "sum50_75"),
            ("Identity reward", "balanced"),
        )
    }
    | {rf"KL, $\lambda={BETA[k]}$": [(EIGHT, f"{k}-{s}") for s in seeds] for k, seeds in PENALIZED.items()}
}


def remedies(size, groups, base, new):
    """The rows of one size. ``new``: accuracy for new manners by (folder, run), in percent."""
    values = lambda x: " & ".join(f"${100 * x[k]:.1f}$" for k in ("DA", "manner"))  # noqa: E731
    lines = [rf"Untrained & -- & {values(base)} & ${new[UNTRAINED[size]]:.1f}$ & ${100 * base['case']:.1f}$ & -- \\"]
    for group, rows in groups.items():
        part = []
        for label, names in rows.items():
            if label.startswith("KL") and names[0][1].partition("-")[0] in STOPPED:
                names = [key for key in names if read(*key, size)]
            found = [read(*key, size) for key in names]
            if found and all(found) and (label.startswith(("KL", OTHERS)) or all(key in new for key in names)):
                means = {k: mean(r[k] for r in found) for k in ("DA", "manner", "case")}
                unseen = f"${mean(new[key] for key in names):.1f}$" if all(key in new for key in names) else "--"
                part.append(
                    rf"{label} & {len(found)} & {values(means)} & {unseen} & "
                    rf"${100 * means['case']:.1f}$ & {sum(r['lost'] for r in found)} \\"
                )
        if part and group:
            part = [r"\addlinespace[2pt]", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{group}}}}} \\", *part]
        lines += part
    return lines


def body(bases, new):
    """``bases``: size -> reading of the untrained patient."""
    title = lambda size: rf"\multicolumn{{7}}{{@{{}}l}}{{Qwen3-{size}}} \\"  # noqa: E731
    lines = [title("4B"), *remedies("4B", BODY, bases["4B"], new), r"\midrule"]
    lines += [title("8B"), *remedies("8B", EIGHT_BODY, bases["8B"], new)]
    return [
        r"\begin{table}[t]",
        r"\caption{Ways to keep the voice, on 60 development cases (\%, mean over runs). Man.\ and Case are "
        r"recognition by Qwen3-14B. New is the accuracy of the classifier for the four new manners. Lost counts the "
        r"runs that lose the voice by the criterion of Section~\ref{sec:interchangeable}. Other runs: three runs of "
        r"Vanilla GRPO, each with two of the identity reward, none of which chose the weights. The 8B rows read "
        r"replies as sampled. In the spoken words alone, one seed of the sum and one of the identity reward lose "
        r"the voice.}",
        r"\label{tab:remedies}",
        r"\centering\footnotesize\setlength{\tabcolsep}{1.2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Policy} & Runs & DA$\uparrow$ & Man.$\uparrow$ & New$\uparrow$ & Case$\uparrow$ "
        r"& Lost$\downarrow$ \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main_seeds():
    """DA and manner recognition of Vanilla GRPO over the seeds whose layers were removed, per size."""
    text = []
    for size, run in (("4B", OLD), ("8B", EIGHT)):
        found = [load(run, f"vanilla-{s}", "dev") for s in SEEDS]
        da, manner = (100 * mean(x[key] for x in found) for key in ("DA", "manner"))
        text.append(rf"{da:.1f}\% and {manner:.1f}\% at {size}")
    return f"are {text[0]} and {text[1]} "


def line(label, found, manners, base):
    """``found``: readings of ``verdict.read``. ``manners``: manner per patient for each run, ``base`` the untrained."""
    d = paired(manners, [base] * len(manners))
    value = lambda key: 100 * mean(r[key] for r in found)  # noqa: E731
    return (
        rf"{label} & {len(found)} & ${value('DA'):.1f}$ & ${value('joint'):.1f}$ & ${value('manner'):.1f}$ & "
        rf"${100 * d['delta']:+.1f}$ $[{100 * d['ci'][0]:+.1f},{100 * d['ci'][1]:+.1f}]$ & "
        rf"${mean(r['accuracy'] for r in found):.1f}$ & ${value('case'):.1f}$ & ${value('F'):.1f}$ & "
        rf"${mean(r['words'] for r in found):.0f}$ & {sum(r['lost'] for r in found)} \\"
    )


def block(size, rows):
    base = load(*UNTRAINED[size], "dev")
    start = " & ".join(f"${100 * base[k]:.1f}$" for k in ("DA", "joint", "manner"))
    rest = " & ".join(f"${x:.1f}$" for x in (classifier(*UNTRAINED[size]), 100 * base["case"], 100 * base["F"]))
    lines = [rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{Qwen3-{size}}}}} \\"]
    lines += [rf"None (untrained) &  & {start} &  & {rest} & ${base['words']:.0f}$ &  \\"]
    for label, names in rows.items():
        done = [(key, r) for key in names if (r := read(*key, size))]
        if done:
            manners = [load(*key, "dev")["manner_by"] for key, _ in done]
            lines.append(line(label, [r for _, r in done], manners, base["manner_by"]))
            print(lines[-1])
    return lines


def main():
    lines = [*block("4B", ROWS), r"\midrule", *block("8B", EIGHT_ROWS)]
    write(
        "remedies",
        body({size: load(*key, "dev") for size, key in UNTRAINED.items()}, accuracies(*stored()) | reminded()),
    )
    write(
        "objectives",
        [
            r"\begin{table*}[t]",
            r"\caption{What the objective does to the reaction and the voice, on 60 development cases (\%). "
            r"The rows of a size share the prompts, the budget and the training reader. Adapter rows reuse the trained "
            r"models of the first row and add only a share of the adapter, or its other layers, at inference. "
            r"The copies without some layers come from the three main seeds, whose DA and manner recognition "
            + main_seeds()
            + r"with the full adapter. "
            r"Diff.\ is manner recognition "
            r"minus the untrained patient, with 95\% intervals over patients. Lost counts the runs that meet the "
            r"criterion of Table~\ref{tab:runs}.}\label{tab:objectives}",
            r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccccc@{}}",
            r"\toprule",
            r"\textbf{Reward} & Runs & DA$\uparrow$ & Joint$\uparrow$ & Manner$\uparrow$ & Diff.\ and 95\% CI & "
            r"Classifier & Case$\uparrow$ & F$\downarrow$ & Words & Lost \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table*}",
        ],
    )


if __name__ == "__main__":
    main()
