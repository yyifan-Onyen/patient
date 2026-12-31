"""Every number of the paper: LaTeX tables and the values that the text quotes. A missing reading prints as ``--``.

bash scripts/run.sh analysis.tables
"""

from pathlib import Path
from statistics import mean

from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json, read_jsonl
from patientrsi.evaluate import SEEDS, STYLES, design, load_replies
from patientrsi.protocol import CONFIG, RUNS, K

from . import surface
from .classifier import inputs
from .results import POLICIES, difference, group, lost, spread

TABLES = Path(CONFIG["repo"]) / "docs/paper/tables"
MAIN = CONFIG["test_judge"]
NAMES = {
    "untrained": "Untrained",
    "rules": "Untrained + Rules",
    "sft": "SFT",
    "dpo": "DPO",
    "similarity": r"\Vanilla{}",
    "reaction": "Reaction reward",
    "identity": "Identity reward",
    "merged": r"\textbf{\Ours{}}",
    "kl": "Reaction reward + KL",
    "remind": "Reaction reward + reminder",
}
COMPACT = NAMES | {  # for tables of one column
    "reaction": "Reaction only",
    "identity": "Identity only",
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


def column(size, rows, key, spreads=True):
    """Row -> cell of one measure. The best mean is set in bold and the second best underlined."""
    found = {row: spread(runs, key) for row in rows if (runs := group(size, row))}
    order = sorted({round(100 * v, 1) for v, _ in found.values()}, reverse=key not in LOWER)
    cells = dict.fromkeys(rows, "--")
    for row, (value, sd) in found.items():
        sd = sd if spreads else None
        cell = number(value, sd)
        rank = order.index(round(100 * value, 1))
        if len(found) > 2 and rank < 2:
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


def two_sizes(name, caption, rows, keys, lines=()):
    columns = [column(size, rows, k) for size in ("4b", "8b") for k in keys]
    n = len(keys)
    head = heads(SHORT[k] for _ in range(2) for k in keys)
    write(
        name,
        rf"""\begin{{table*}}[t]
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
\end{{table*}}""",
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
        r"What each part of \Ours{} contributes (test set, \%, three evaluation seeds).",
        ("untrained", "reaction", "identity", "merged"),
        ("DA", "manner", "classifier", "case", "joint"),
        lines=("reaction", "merged"),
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


def example_table():
    """What the first test patient of every manner says first after an unexplained term. No reply was picked by hand."""
    cards, items = design("test")
    rows = ("untrained", "reaction", "merged")
    said = {row: load_replies("test", POLICIES["4b"][row], SEEDS[0])[2] for row in rows}
    body = []
    for manner in STYLES:
        n = next(i for i, it in enumerate(items) if it["family"] == "R7" and cards[it["patient_id"]]["style"] == manner)
        texts = [items[n]["line_b"], *(said[row][(2 * n + 1) * K]["text"] for row in rows)]
        body.append(" & ".join([manner.capitalize(), *map(escape, texts)]) + r" \\")
    lines = "\n\\addlinespace\n".join(body)
    write(
        "example",
        rf"""\begin{{table*}}[t]
\centering\footnotesize\setlength{{\tabcolsep}}{{4pt}}
\caption{{Replies of Qwen3-4B patients to an unexplained term, which calls for a question. For each manner of speaking,
we show the first reply of the first test patient.}}
\label{{tab:example}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lYYYY@{{}}}}
\toprule
\textbf{{Manner}} & \textbf{{Clinician}} & \textbf{{Untrained}} & \textbf{{Reaction reward}} & \textbf{{\Ours{{}}}} \\
\midrule
{lines}
\bottomrule
\end{{tabularx}}
\end{{table*}}""",
    )


def escape(text):
    for mark, tex in {"’": "'", "“": "``", "”": "''", "…": r"\ldots{}", "&": r"\&", "%": r"\%", "$": r"\$"}.items():
        text = text.replace(mark, tex)
    return text


def values():
    r"""``\val{4b}{merged}{DA}``, ``\val{4b}{merged}{case-Asking-plus}`` and ``\gap{4b}{merged}{reaction}{DA}``."""
    out = [r"\newcommand{\inputaccuracy}{" + number(mean(inputs("test").values())) + "}"]
    trained = ("rules", "sft", "dpo", "similarity", "reaction", "identity", "kl", "remind")
    pairs = [("merged", other) for other in ("untrained", *trained)] + [(m, "untrained") for m in trained]
    pairs += [(m, "reaction") for m in ("identity", "kl", "remind")] + [("similarity", "sft")]
    for size, rows in POLICIES.items():
        chosen = RUNS / f"main-{size}" / "preferences/pairs.jsonl"
        out += [rf"\setvalue{{pairs-{size}}}{{{len(read_jsonl(chosen)):,}}}"] if chosen.exists() else []
        for row, policy in rows.items():
            if not (runs := group(size, row)):
                continue
            found = {key: number(spread(runs, key)[0]) for key in (*SHORT, "OR")}
            found["words"] = f"{mean(r['words'] for r in runs):.1f}"
            found["settled"] = f"{100 * spread(runs, 'settled')[0]:.0f}"
            for manner, h in surface.habits(policy).items():
                found[f"phrase-{manner}"], found[f"curly-{manner}"] = (f"{100 * h[k]:.0f}" for k in ("share", "curly"))
            for f, name in PRACTICES.items():
                for i, side in enumerate(("plus", "minus")):
                    found[f"case-{name}-{side}"] = f"{100 * mean(r['turns'][f][i] for r in runs):.0f}"
                    found[f"repeat-{name}-{side}"] = f"{100 * surface.by_turn(policy)[f, 'ab'[i]][1]:.0f}"
            out += [rf"\setvalue{{{size}-{row}-{key}}}{{{value}}}" for key, value in found.items()]
        for ours, other in pairs:
            a, b = (group(size, row) if row in rows else [] for row in (ours, other))
            for key in ("DA", "manner", "classifier", "case", "joint") if a and b else ():
                d, low, high = (100 * x for x in difference(a, b, key))
                text = f"{d:.1f} [{low:.1f}, {high:.1f}]".replace("-", r"\textminus{}")
                out.append(rf"\setvalue{{gap-{size}-{ours}-{other}-{key}}}{{{text}}}")
                out.append(rf"\setvalue{{size-{size}-{ours}-{other}-{key}}}{{{abs(d):.1f}}}")
    write("values", "\n".join(out))


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    main_table()
    rewards_table()
    keep_table()
    practices_table()
    case_table()
    surface_table()
    example_table()
    validation_table()
    values()
    print("Wrote", TABLES)


if __name__ == "__main__":
    main()
