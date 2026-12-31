"""Every number of the paper: LaTeX tables and the values that the text quotes. A missing reading prints as ``--``.

bash scripts/run.sh analysis.tables
"""

from pathlib import Path
from statistics import mean

from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json, read_jsonl
from patientrsi.evaluate import SEEDS, STYLES
from patientrsi.protocol import CONFIG, RUNS

from . import information, surface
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
    "identity": "Identity reward, not merged",
    "merged": r"\textbf{\Ours{}}",
    "longer": "Reaction reward, twice the budget",
    "unchecked": "Reaction reward, no case check",
    "kl": "Reaction reward + KL",
    "remind": "Reaction reward + reminder",
}
COMPACT = NAMES | {  # for tables of one column
    "reaction": "Reaction only",
    "identity": "Identity only",
    "unchecked": "Reaction, no check",
    "kl": "Reaction + KL",
    "remind": "Reaction + reminder",
}
SHORT = {"DA": "DA", "manner": "Manner", "classifier": "Classifier", "case": "Case", "joint": "Joint", "F": "F"}
PRACTICES = {
    "R1": "Asking",
    "R4": "Emotion",
    "R5": "Disclosure",
    "R6": "Change",
    "R7": "Explaining",
    "R8": "Summarizing",
}
LOWER = ("F", "OR")  # smaller is better


def write(name, text):
    (TABLES / f"{name}.tex").write_text("% Written by analysis/tables.py. Do not edit.\n" + text.rstrip() + "\n")


def number(value, sd=None):
    text = f"{100 * value:.1f}"
    return text if sd is None else rf"{text}\sd{{{100 * sd:.1f}}}"


def heads(titles):
    return " & ".join(rf"\textbf{{{x}}}" for x in titles)


def column(size, rows, key, judge=MAIN, best=True, spreads=True):
    """Row -> cell of one measure. The best mean is set in bold and the second best underlined."""
    found = {row: spread(runs, key) for row in rows if (runs := group(size, row, judge=judge))}
    order = sorted({round(100 * v, 1) for v, _ in found.values()}, reverse=key not in LOWER)
    cells = dict.fromkeys(rows, "--")
    for row, (value, sd) in found.items():
        sd = sd if spreads else None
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
\centering\footnotesize\setlength{{\tabcolsep}}{{1.9pt}}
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
        r"Results on the 240 test patients (\%), read by gpt-oss-20b. Every policy is trained once. "
        r"Mean and standard deviation over three evaluation seeds. DA is 50\% for a patient that ignores the "
        r"clinician. Guessing gives 25\% for Manner and Case, and the clinician turns alone give \inputaccuracy\% for "
        r"Classifier. The best mean of a column is bold and the second best is underlined.",
        ("untrained", "rules", "sft", "dpo", "similarity", "merged"),
        ("DA", "manner", "classifier", "case", "joint"),
        lines=("sft", "merged"),
    )


def rewards_table():
    two_sizes(
        "rewards",
        r"What each part of \Ours{} contributes (test set, \%, three evaluation seeds). ``Twice the "
        r"budget'' trains the reaction reward for twice as many steps, which uses as many replies as \Ours{}.",
        ("untrained", "similarity", "reaction", "longer", "identity", "merged"),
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
        losses[row] = f"{lost(runs, untrained)}/{len(runs)}" if done else "--"
    columns = [*(column("4b", rows, k, spreads=False) for k in keys), losses]
    write(
        "keep",
        rf"""\begin{{table}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{Ways to keep the manner of speaking with Qwen3-4B (test set, \%, means over three evaluation
seeds). ``Lost'' counts the evaluation seeds
in which Manner is significantly below the untrained patient and Classifier is lower as well.}}
\label{{tab:keep}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Method}} & {heads(SHORT[k] for k in keys)} & \textbf{{Lost}} \\
\midrule
{grid(columns, rows, ("reaction", "merged"), COMPACT)}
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
\caption{{Training with the frozen policy itself as judge or with another model (test set, \%). The test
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


def by_size(rows, cells, width):
    """Body of a table with one block per model size. ``cells`` turns a policy and its runs into the cells of a row."""
    out = []
    for size, title in (("4b", "Qwen3-4B"), ("8b", "Qwen3-8B")):
        out.append(rf"\midrule \multicolumn{{{width + 1}}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for row in (r for r in rows if r in POLICIES[size]):
            runs = group(size, row)
            out.append(
                " & ".join([NAMES[row], *(cells(POLICIES[size][row], runs) if runs else ["--"] * width)]) + r" \\"
            )
    return "\n".join(out)


def practices_table():
    """DA by practice, reply length, over-reaction and case errors."""

    def cells(_, runs):
        out = [number(mean(r["families"][f] for r in runs)) for f in FAMILIES]
        out += [number(mean(r[k] for r in runs)) for k in ("OR", "F")]
        return [*out, f"{mean(r['words'] for r in runs):.1f}"]

    rows = ("untrained", "rules", "sft", "dpo", "similarity", "reaction", "identity", "merged")
    head = heads(PRACTICES[f] for f in FAMILIES)
    write(
        "by_practice",
        rf"""\begin{{table*}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{3pt}}
\caption{{DA by practice, over-reaction on null pairs (OR), case errors (F) and reply length in words (test set, \%
except for words, means over three evaluation seeds).}}
\label{{tab:by_practice}}
\begin{{tabular}}{{@{{}}lccccccccc@{{}}}}
\toprule
\textbf{{Method}} & {head} & \textbf{{OR}} & \textbf{{F}} & \textbf{{Words}} \\
{by_size(rows, cells, len(FAMILIES) + 3)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def case_table():
    """Case after each turn of a pair. A patient that withholds as intended gives the judge little to go by."""

    def cells(_, runs):
        return [f"{100 * mean(r['turns'][f][side] for r in runs):.0f}" for f in FAMILIES for side in (0, 1)]

    rows = ("untrained", "sft", "dpo", "similarity", "reaction", "remind", "merged")
    n = len(FAMILIES)
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{PRACTICES[f]}}}}}" for f in FAMILIES)
    write(
        "case_by_turn",
        rf"""\begin{{table*}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{4pt}}
\caption{{Case after each of the two clinician turns of a pair (test set, \%, means over three evaluation seeds).
Guessing gives 25\%.}}
\label{{tab:case_by_turn}}
\begin{{tabular}}{{@{{}}l{"cc" * n}@{{}}}}
\toprule
\textbf{{Method}} & {head} \\
& {" & ".join(["$a^+$ & $a^-$"] * n)} \\
{by_size(rows, cells, 2 * n)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def surface_table():
    """Repeated phrases and typography by manner, and Manner without the typography."""

    def cells(policy, _):
        found = surface.habits(policy)
        out = [f"{100 * found[m][k]:.0f}" for k in ("share", "curly") for m in STYLES]
        ready = all(surface.path(policy, seed, MAIN).exists() for seed in SEEDS)
        return [*out, number(surface.manner(policy, MAIN)) if ready else "--"]

    rows = ("untrained", "similarity", "reaction", "remind", "identity", "merged")
    manners = heads(m.capitalize() for m in STYLES)
    write(
        "surface",
        rf"""\begin{{table*}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{3pt}}
\caption{{Surface habits of the four manners of speaking (test set, \%, all replies of three evaluation seeds). Repeated
phrase: share of replies that contain the most frequent five-word sequence of the manner. Curly apostrophes: their
share among all apostrophes. Manner: read again after making all apostrophes straight.}}
\label{{tab:surface}}
\begin{{tabular}}{{@{{}}lccccccccc@{{}}}}
\toprule
& \multicolumn{{4}}{{c}}{{\textbf{{Repeated phrase}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Curly apostrophes}}}} & \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-9}}
\textbf{{Method}} & {manners} & {manners} & \textbf{{Manner}} \\
{by_size(rows, cells, 2 * len(STYLES) + 1)}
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
\caption{{The reaction reward with and without the case check, Qwen3-4B (test set, \%).}}
\label{{tab:unchecked}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{Method}} & {heads(SHORT[k] for k in keys)} \\
\midrule
{grid([column("4b", rows, k, best=False) for k in keys], rows, names=COMPACT)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


READINGS = {
    "facts": "New facts",
    "concern": "Emotion",
    "hidden": "Disclosure",
    "talk:change": "Change talk",
    "talk:against": "Resistance",
    "clarify": "Clarification",
    "correction": "Correction",
    "fidelity:problem": "Case error",
}


def validation_table():
    """Precision and recall of every judge on the constructed replies."""
    judges = (
        ("main-4b", "qwen3_4b", "Qwen3-4B"),
        ("main-8b", "qwen3_8b", "Qwen3-8B"),
        ("main-4b", "oss_20b", "gpt-oss-20b"),
        ("main-4b", "qwen3_14b", "Qwen3-14B"),
    )
    columns = []
    for run, name, _ in judges:
        file = RUNS / run / "judges" / f"{name}.json"
        sets = read_json(file)["sets"] if file.exists() else {}
        for label in "AB":
            found = {k: f"{v['precision']:.2f}/{v['recall']:.2f}" for k, v in sets.get(label, {}).items()}
            columns.append({k: found.get(k, "--") for k in READINGS})
    top = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{title}}}}}" for *_, title in judges)
    write(
        "validation",
        rf"""\begin{{table*}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{3.4pt}}
\caption{{Precision/recall of the judges on 480 constructed replies with known answers. Set A chose how each judge is
asked, and set B only checks the choice. Qwen3-4B and Qwen3-8B judge the training, gpt-oss-20b and Qwen3-14B the test.}}
\label{{tab:validation}}
\begin{{tabular}}{{@{{}}lcccccccc@{{}}}}
\toprule
& {top} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(l){{8-9}}
\textbf{{Reading}} & {" & ".join(["Set A & Set B"] * 4)} \\
\midrule
{grid(columns, READINGS, names=READINGS)}
\bottomrule
\end{{tabular}}
\end{{table*}}""",
    )


def information_table():
    """What a reply tells about the manner, from the likelihoods of the policy."""
    rows, body = ("untrained", "sft", "dpo", "similarity", "reaction", "identity", "merged"), []
    for size, title in (("4b", "Qwen3-4B"), ("8b", "Qwen3-8B")):
        body.append(rf"\midrule \multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for row in rows:
            cells = []
            for kind, keys in (("trained", ("manner", "observer", "turn")), ("new", ("manner", "observer"))):
                found = information.load(POLICIES[size][row], kind)
                for key in keys:
                    if not found:
                        cells.append("--")
                        continue
                    value = mean(v[key] for v in found.values())
                    cells.append(f"{100 * value:.0f}" if key == "observer" else f"{value:.2f}")
            body.append(" & ".join([COMPACT[row], *cells]) + r" \\")
    write(
        "information",
        rf"""\begin{{table}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{What one reply tells, computed from the likelihoods of each policy (24 development patients). Manner is the
information about the four manners of speaking (at most 2 bits), Obs.\ how often (\%) an ideal observer names the manner
(guessing 25), and Turn the information about which of two clinician turns was said (at most 1 bit).}}
\label{{tab:information}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{\textbf{{Trained manners}}}} & \multicolumn{{2}}{{c}}{{\textbf{{New manners}}}} \\
\cmidrule(lr){{2-4}}\cmidrule(l){{5-6}}
\textbf{{Method}} & Manner & Obs. & Turn & Manner & Obs. \\
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
    )


def values():
    r"""``\val{4b}{merged}{DA}``, ``\val{4b}{merged}{case-Asking-plus}`` and ``\gap{4b}{merged}{reaction}{DA}``."""
    out = [r"\newcommand{\inputaccuracy}{" + number(mean(inputs("test").values())) + "}"]
    pairs = [
        ("merged", other)
        for other in ("untrained", "rules", "sft", "dpo", "similarity", "reaction", "identity", "merged_other")
    ]
    pairs += [(m, "untrained") for m in ("rules", "sft", "dpo", "similarity", "reaction", "identity", "longer", "kl")]
    pairs += [
        ("merged", "remind"),
        ("remind", "untrained"),
        ("remind", "reaction"),
        ("kl", "reaction"),
        ("longer", "reaction"),
    ]
    pairs += [
        ("identity", "reaction"),
        ("unchecked", "reaction"),
        ("similarity", "sft"),
        ("reaction", "reaction_other"),
    ]
    for size, rows in POLICIES.items():
        chosen = RUNS / f"main-{size}" / "preferences/pairs.jsonl"
        out += [rf"\setvalue{{pairs-{size}}}{{{len(read_jsonl(chosen)):,}}}"] if chosen.exists() else []
        for judge, mark in ((MAIN, ""), (SECOND, "-second")):
            for row in rows:
                if runs := group(size, row, judge=judge):
                    for key in ("DA", "manner", "classifier", "case", "joint", "F", "OR"):
                        out.append(rf"\setvalue{{{size}-{row}-{key}{mark}}}{{{number(spread(runs, key)[0])}}}")
                    out.append(rf"\setvalue{{{size}-{row}-words{mark}}}{{{mean(r['words'] for r in runs):.1f}}}")
                    if not mark:
                        for m, h in surface.habits(rows[row]).items():
                            out.append(rf"\setvalue{{{size}-{row}-phrase-{m}}}{{{100 * h['share']:.0f}}}")
                            out.append(rf"\setvalue{{{size}-{row}-curly-{m}}}{{{100 * h['curly']:.0f}}}")
                    for f, name in PRACTICES.items():
                        for i, side in enumerate(("plus", "minus")):
                            value = f"{100 * mean(r['turns'][f][i] for r in runs):.0f}"
                            out.append(rf"\setvalue{{{size}-{row}-case-{name}-{side}{mark}}}{{{value}}}")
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
    main_table()
    rewards_table()
    keep_table()
    judges_table()
    practices_table()
    case_table()
    surface_table()
    second_table()
    check_table()
    validation_table()
    information_table()
    values()
    print("Wrote", TABLES)


if __name__ == "__main__":
    main()
