"""Every complete run of Vanilla GRPO on the development set under the criterion of ``verdict``, as a table and macros.

The counts in the text come from here, so a run that keeps its voice changes the sentence and not only the table.

    $OCD_PY -m analysis.runs_table
"""

from patientrsi.protocol import SEEDS

from .acl_tables import write
from .cross import load
from .new_seeds import NEW
from .verdict import FULL, KNOWN, UNTRAINED, classifier, lower, read, second

WORDS = "zero one two three four five six seven eight nine".split()


def ordinal(name):
    return "first second third fourth fifth sixth".split()[(*SEEDS, *NEW).index(int(name[-8:]))]


def share(k, n, of="of"):
    """all seven, or six of seven."""
    return f"all {WORDS[n]}" if k == n else f"{WORDS[k]} {of} {WORDS[n]}"


def macros(rows, before):
    """``rows`` maps (run, name) to the reading of ``verdict.read``, ``before`` a size to its untrained words."""
    fresh = [r for k, r in rows.items() if k not in KNOWN]
    lost = [r for r in rows.values() if r["lost"]]
    (_, name), long = max(rows.items(), key=lambda kv: kv[1]["words"])
    values = dict(
        lost=share(len(lost), len(rows)),
        fresh=WORDS[len(fresh)],
        freshlost=share(sum(r["lost"] for r in fresh), len(fresh), "of the"),
        bound=f"{100 * lower(len(lost), len(rows)):.0f}",
        longrun=f"{ordinal(name)} {long['size']} run",
        longbase=f"{before[long['size']]:.0f}",
        longwords=f"{long['words']:.0f}",
        longmanner=f"{100 * long['manner']:.1f}",
    )
    return [rf"\newcommand{{\runs{k}}}{{{v}}}" for k, v in values.items()]


def line(label, r, plain):
    difference = "" if plain else f"${100 * r['delta']:+.1f}$ $[{100 * r['ci'][0]:+.1f},{100 * r['ci'][1]:+.1f}]$"
    o20 = "" if r["second"] is None else f"${r['second']:.1f}$"
    mark = "" if plain else ("yes" if r["lost"] else "no")
    return (
        rf"{label} & ${100 * r['DA']:.1f}$ & ${r['words']:.0f}$ & ${100 * r['manner']:.1f}$ & {difference} & {o20} & "
        rf"${r['accuracy']:.1f}$ & {mark} \\"
    )


def table(groups):
    """``groups``: size, the untrained reading, then (label, reading) for each run."""
    out = [
        r"\begin{table*}[t]",
        r"\caption{Every complete run of Vanilla GRPO on 60 development cases (\%). Diff.\ is manner recognition by "
        r"Qwen3-14B minus the untrained patient, with 95\% intervals over patients. A voice counts as lost if this "
        r"interval lies below zero and the classifier is less accurate than before training. * marks the runs that "
        r"we read after fixing this criterion.}\label{tab:runs}",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Run} & \textbf{DA} & \textbf{Words} & \textbf{Manner} & \textbf{Diff.\ and 95\% CI} & "
        r"\textbf{gpt-oss-20b} & \textbf{Classifier} & \textbf{Lost} \\",
    ]
    for size, base, runs in groups:
        out += [
            r"\midrule",
            rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{Qwen3-{size}}}}} \\",
            line("Untrained", base, True),
        ]
        out += [line(label, r, False) for label, r in runs]
    return [*out, r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]


def main():
    rows, groups = {}, []
    for size, runs in FULL.items():
        run, name = UNTRAINED[size]
        base = load(run, name, "dev") | dict(accuracy=classifier(run, name), second=second(run, name))
        found = []
        for key in runs:
            if r := read(*key, size):
                rows[key] = r
                number = (*SEEDS, *NEW).index(int(key[1][-8:])) + 1
                found.append((f"Seed {number}" + ("" if key in KNOWN else "*"), r))
        groups.append((size, base, found))
    write("runs", table(groups))
    lines = macros(rows, {size: base["words"] for size, base, _ in groups})
    write("runs_values", lines)
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
