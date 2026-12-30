"""Every number of the paper: LaTeX tables and the values that the text quotes. A missing reading prints as ``--``.

bash scripts/run.sh analysis.tables
"""

from pathlib import Path
from statistics import mean

from ocd_bench.spec import FAMILIES
from patientrsi.protocol import CONFIG

from .classifier import inputs
from .results import POLICIES, difference, group, lost, spread

TABLES = Path(CONFIG["repo"]) / "docs/paper/tables"
MAIN = CONFIG["test_judge"]
SECOND = "qwen3_14b"
NAMES = {
    "untrained": "Untrained",
    "rules": "Untrained + Rules",
    "sft": "SFT",
    "dpo": "DPO",
    "similarity": r"\Vanilla{}",
    "reaction": "Reaction reward",
    "identity": "Reaction + identity, not merged",
    "merged": r"\textbf{\Ours{}}",
    "half": "Reaction reward, twice the budget",
    "unchecked": "Reaction reward, no case check",
    "kl": "Reaction reward + KL",
    "remind": "Reaction reward + reminder",
}
SHORT = {"DA": "DA", "manner": "Manner", "classifier": "Classifier", "case": "Case", "joint": "Joint", "F": "F"}
PRACTICES = {
    "R1": "Question",
    "R4": "Emotion",
    "R5": "Disclosure",
    "R6": "Willingness",
    "R7": "Explanation",
    "R8": "Summary",
}
LOWER = ("F", "OR")  # smaller is better


def write(name, text):
    (TABLES / f"{name}.tex").write_text("% Written by analysis/tables.py. Do not edit.\n" + text.rstrip() + "\n")


def number(value, sd=None):
    text = f"{100 * value:.1f}"
    return text if sd is None else rf"{text}\sd{{{100 * sd:.1f}}}"


def heads(titles):
    return " & ".join(rf"\textbf{{{x}}}" for x in titles)


def column(size, rows, key, judge=MAIN, best=True):
    """Row -> cell of one measure. The best mean is set in bold and the second best underlined."""
    found = {row: spread(runs, key) for row in rows if (runs := group(size, row, judge=judge))}
    order = sorted({round(100 * v, 1) for v, _ in found.values()}, reverse=key not in LOWER)
    cells = dict.fromkeys(rows, "--")
    for row, (value, sd) in found.items():
        cell = number(value, sd)
        rank = order.index(round(100 * value, 1))
        if best and len(found) > 2 and rank < 2:
            cell = rf"\{'best' if rank == 0 else 'second'}{{{number(value)}}}" + (
                "" if sd is None else rf"\sd{{{100 * sd:.1f}}}"
            )
        cells[row] = cell
    return cells


def grid(columns, rows, lines=(), names=NAMES):
    """Body of a table. ``lines`` are rows that start a new block."""
    out = []
    for row in rows:
        if row in lines:
            out.append(r"\midrule")
        out.append(" & ".join([names[row], *(c[row] for c in columns)]) + r" \\")
    return "\n".join(out)


def two_sizes(name, caption, rows, keys, lines=(), wide=True, judge=MAIN):
    columns = [column(size, rows, k, judge) for size in ("4b", "8b") for k in keys]
    n, env = len(keys), "table*" if wide else "table"
    head = heads(SHORT[k] for _ in range(2) for k in keys)
    write(
        name,
        rf"""\begin{{{env}}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{{caption}}}
\label{{tab:{name}}}
\begin{{tabular}}{{@{{}}l{"c" * n}@{{\hskip 9pt}}{"c" * n}@{{}}}}
\toprule
& \multicolumn{{{n}}}{{c}}{{\textbf{{Qwen3-4B}}}} & \multicolumn{{{n}}}{{c}}{{\textbf{{Qwen3-8B}}}} \\
\cmidrule(r{{9pt}}){{2-{n + 1}}}\cmidrule{{{n + 2}-{2 * n + 1}}}
\textbf{{Method}} & {head} \\
\midrule
{grid(columns, rows, lines)}
\bottomrule
\end{{tabular}}
\end{{{env}}}""",
    )


def main_table():
    two_sizes(
        "main",
        r"Results on the 240 test patients (\%), read by gpt-oss-20b. Trained methods report the mean and standard "
        r"deviation of three seeds. DA is 50\% for a patient that ignores the clinician. Guessing gives 25\% for "
        r"Manner and Case, and the clinician turns alone give \inputaccuracy\% for Classifier. The best mean of a "
        r"column is bold and the second best is underlined.",
        ("untrained", "rules", "sft", "dpo", "similarity", "merged"),
        ("DA", "manner", "classifier", "case", "joint"),
        lines=("sft", "merged"),
    )


def rewards_table():
    two_sizes(
        "rewards",
        r"What each part of \Ours{} contributes (test set, \%, three seeds). ``Twice the budget'' averages the "
        r"updates of two reaction runs, which uses as many replies as the two runs behind \Ours{}.",
        ("untrained", "similarity", "reaction", "half", "identity", "merged"),
        ("DA", "manner", "classifier", "joint"),
        lines=("similarity", "merged"),
    )


def keep_table():
    """Ways to keep the manner, 4B only, with the rule that was fixed before reading."""
    rows = ("untrained", "reaction", "kl", "remind", "identity", "merged")
    keys = ("DA", "manner", "classifier", "joint")
    untrained = group("4b", "untrained")
    losses = {}
    for row in rows:
        runs = group("4b", row)
        done = runs and untrained and row != "untrained"
        losses[row] = f"{sum(lost(r, untrained[0]) for r in runs)}/{len(runs)}" if done else "--"
    columns = [*(column("4b", rows, k) for k in keys), losses]
    write(
        "keep",
        rf"""\begin{{table}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{Ways to keep the manner of speaking with Qwen3-4B (test set, \%). ``Lost'' counts the seeds in which Manner
is significantly below the untrained patient and Classifier is lower as well.}}
\label{{tab:keep}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Method}} & {heads(SHORT[k] for k in keys)} & \textbf{{Lost}} \\
\midrule
{grid(columns, rows, ("reaction", "merged"), NAMES | {"identity": "Identity reward, not merged"})}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def judges_table():
    """Training judge: the frozen policy itself against another model. The 8B block needs another test judge, because
    gpt-oss-20b trained its second half."""
    keys, body = ("DA", "manner", "classifier", "joint"), []
    blocks = (
        ("4b", MAIN, "Qwen3-4B patient, read by gpt-oss-20b", "Qwen3-4B (itself)", "Qwen3-8B"),
        ("8b", SECOND, "Qwen3-8B patient, read by Qwen3-14B", "Qwen3-8B (itself)", "gpt-oss-20b"),
    )
    for size, judge, title, own, other in blocks:
        body.append(rf"\midrule \multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        rows = ("reaction", "reaction_other", "merged", "merged_other")
        columns = [column(size, rows, k, judge, best=False) for k in keys]
        for row in rows:
            method = "Reaction reward" if row.startswith("reaction") else r"\Ours{}"
            trained = other if row.endswith("_other") else own
            body.append(" & ".join([method, trained, *(c[row] for c in columns)]) + r" \\")
    write(
        "judges",
        rf"""\begin{{table*}}[t]
\centering\footnotesize
\caption{{Training with the frozen policy itself as judge or with another model (test set, \%, three seeds). The test
judge never judged the training of a run in its block.}}
\label{{tab:judges}}
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
\textbf{{Method}} & \textbf{{Training judge}} & {heads(SHORT[k] for k in keys)} \\
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def practices_table():
    """DA by practice, reply length, over-reaction and case errors."""
    rows, blocks = ("untrained", "rules", "sft", "dpo", "similarity", "reaction", "identity", "merged"), []
    for size, title in (("4b", "Qwen3-4B"), ("8b", "Qwen3-8B")):
        blocks.append(rf"\midrule \multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for row in rows:
            if not (runs := group(size, row)):
                cells = ["--"] * (len(FAMILIES) + 3)
            else:
                cells = [number(mean(r["families"][f] for r in runs)) for f in FAMILIES]
                cells += [number(mean(r[k] for r in runs)) for k in ("OR", "F")]
                cells.append(f"{mean(r['words'] for r in runs):.1f}")
            blocks.append(" & ".join([NAMES[row], *cells]) + r" \\")
    head = heads(PRACTICES[f] for f in FAMILIES)
    write(
        "by_practice",
        rf"""\begin{{table*}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{4pt}}
\caption{{DA by practice, over-reaction on null pairs (OR), case errors (F) and reply length in words (test set, \%
except for words, means over seeds).}}
\label{{tab:by_practice}}
\begin{{tabular}}{{@{{}}lccccccccc@{{}}}}
\toprule
\textbf{{Method}} & {head} & \textbf{{OR}} & \textbf{{F}} & \textbf{{Words}} \\
{chr(10).join(blocks)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def second_table():
    two_sizes(
        "second_judge",
        r"The comparison of Table~\ref{tab:main} read by a second test judge, Qwen3-14B (\%).",
        ("untrained", "rules", "sft", "dpo", "similarity", "reaction", "merged"),
        ("DA", "manner", "case", "joint"),
        lines=("sft", "merged"),
        judge=SECOND,
    )


def check_table():
    rows, keys = ("untrained", "reaction", "unchecked"), ("DA", "F", "manner", "classifier")
    write(
        "unchecked",
        rf"""\begin{{table}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{3pt}}
\caption{{The reaction reward with and without the case check, Qwen3-4B (test set, \%, three seeds).}}
\label{{tab:unchecked}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{Method}} & {heads(SHORT[k] for k in keys)} \\
\midrule
{grid([column("4b", rows, k, best=False) for k in keys], rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def values():
    r"""``\val{4b}{merged}{DA}`` and ``\gap{4b}{merged}{reaction}{DA}`` for the text."""
    out = [r"\newcommand{\inputaccuracy}{" + number(mean(inputs("test").values())) + "}"]
    pairs = [
        ("merged", other)
        for other in ("untrained", "rules", "sft", "dpo", "similarity", "reaction", "identity", "merged_other")
    ]
    pairs += [(m, "untrained") for m in ("rules", "sft", "dpo", "similarity", "reaction", "identity", "half", "kl")]
    pairs += [("remind", "untrained"), ("remind", "reaction"), ("kl", "reaction"), ("half", "reaction")]
    pairs += [
        ("identity", "reaction"),
        ("unchecked", "reaction"),
        ("similarity", "sft"),
        ("reaction", "reaction_other"),
    ]
    for size, rows in POLICIES.items():
        for judge, mark in ((MAIN, ""), (SECOND, "-second")):
            for row in rows:
                if runs := group(size, row, judge=judge):
                    for key in ("DA", "manner", "classifier", "case", "joint", "F", "OR"):
                        out.append(rf"\setvalue{{{size}-{row}-{key}{mark}}}{{{number(spread(runs, key)[0])}}}")
                    out.append(rf"\setvalue{{{size}-{row}-words{mark}}}{{{mean(r['words'] for r in runs):.1f}}}")
            for ours, other in pairs:
                if ours not in rows or other not in rows:
                    continue
                a, b = group(size, ours, judge=judge), group(size, other, judge=judge)
                for key in ("DA", "manner", "classifier", "case", "joint") if a and b else ():
                    d, low, high = (100 * x for x in difference(a, b, key))
                    text = f"{d:.1f} [{low:.1f}, {high:.1f}]".replace("-", r"\textminus{}")
                    out.append(rf"\setvalue{{gap-{size}-{ours}-{other}-{key}{mark}}}{{{text}}}")
                    out.append(rf"\setvalue{{size-{size}-{ours}-{other}-{key}{mark}}}{{{abs(d):.1f}}}")
    write("values", "\n".join(out))


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    for table in (
        main_table, rewards_table, keep_table, judges_table, practices_table, second_table, check_table, values
    ):  # fmt: skip
        table()
    print("Wrote", TABLES)


if __name__ == "__main__":
    main()
