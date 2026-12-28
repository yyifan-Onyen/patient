"""Report closed pairs and the one-word transfer separately. No source texts."""

import argparse
from pathlib import Path

from . import freeze, story_eval, story_probe

PAPER = Path("docs/paper/binding")


def display(arm, t):
    return "Frozen" if arm == "frozen" else f"{arm.title()} {t}"


def header():
    return r"""\begin{table*}[t]\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}
\toprule
& & \multicolumn{4}{c}{All (131)} & \multicolumn{4}{c}{Exact (106)} & \multicolumn{4}{c}{Other (25)}\\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(l){11-14}
Size & Options & First & Two & Swap & Four & First & Two & Swap & Four & First & Two & Swap & Four\\
\midrule"""


def sub(scores, arm, b, t):
    name = f"frozen-{b}" if arm == "frozen" else f"recall-{b}-{arm}-{t}"
    data = scores[name]["open"]
    record = freeze.load(story_eval.DEST / f"{name}.json")
    assert freeze.hashof(record) == scores[name]["input"]
    docs = story_probe.story.open_docs(story_probe.story.corpus())
    copy = sum(
        z["plain"] == story_probe.pronoun(d.history) for z, d in zip(record["open"]["predictions"], docs, strict=True)
    )
    numbers = [copy] + [data[k]["both"] for k in story_eval.OPEN]
    numbers += [data["transposed"][k] for k in ("gained", "lost")] + [data["checked"]["gained"]]
    assert data["checked"]["lost"] == 0
    return list(map(str, numbers))


def scores_table(sizes, scores):
    width = 1 + 7 * len(sizes)
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * (width - 1) + r"@{}}",
        r"\toprule",
        "Reader " + " ".join(r"& \multicolumn{7}{c}{" + f"{b}B, no options" + "}" for b in sizes) + r"\\",
        "".join(r"\cmidrule(lr){" + f"{j}-{j + 6}" + "}" for j in range(2, width, 7)),
        "and seed " + " & Copy & Raw & Swap & Check & $+S$ & $-S$ & $+C$" * len(sizes) + r"\\",
        r"\midrule",
    ]
    for arm in ("frozen", "vanilla", "paired", "shuffle"):
        for t in [None] if arm == "frozen" else (27, 37, 47):
            fields = [display(arm, t)]
            for b in sizes:
                fields.extend(sub(scores[b], arm, b, t))
            lines.append(" & ".join(fields) + r"\\")
        lines.append(r"\addlinespace[2pt]")
    lines[-1] = r"\bottomrule\end{tabular*}"
    return lines


def control_table(sizes, scores):
    plan = freeze.hashof(story_probe.design())
    lines = [
        r"\par\medskip",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"& & \multicolumn{3}{c}{Block pronoun} & \multicolumn{3}{c}{Name the referent}\\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
        r"Size & Reader & Raw & Swap & Check & Raw & Swap & Check\\",
        r"\midrule",
    ]
    for b in sizes:
        report = freeze.load(story_probe.HERE / f"summary-{b}.json")
        assert report["study"] == plan
        for name in (f"frozen-{b}", f"recall-{b}-vanilla-27"):
            reader = report["results"][name]
            fields = [f"{b}B", "Frozen" if name.startswith("frozen-") else "Vanilla 27"]
            for mode in ("original", "block", "ask"):
                counts = reader[mode]["totals"]
                for metric in story_eval.OPEN:
                    if mode == "original":
                        assert counts[metric][1] == scores[b][name]["open"][metric]["both"]
                    else:
                        fields.append(str(counts[metric][1]))
            lines.append(" & ".join(fields) + r"\\")
    lines.append(r"\bottomrule\end{tabular*}")
    return lines


def table(sizes, probes=True):
    registry = freeze.hashof(story_eval.procedure())
    lines = [header()]
    scores = {}
    for b in sizes:
        receipt = freeze.load(story_eval.DEST / f"summary-{b}.json")
        assert receipt["plan"] == registry
        primary = receipt["results"]
        scores[b] = primary
        closed = primary[f"frozen-{b}"]["closed"]
        values = [str(closed[group][m]["both"]) for group in ("all", "reversible", "other") for m in story_eval.CLOSED]
        lines.append(f"{b}B & Frozen & " + " & ".join(values) + r"\\")
    lines.append(r"\bottomrule\end{tabular*}\par\medskip")
    lines.extend(scores_table(sizes, scores))
    if probes:
        lines.extend(control_table(sizes, scores))
    lines.append(r"""\caption{Switchable Winograd pairs from \citet{trichelair2019how}. With options, First reads once,
Two reverses the menu for a second reading, Swap exchanges words instead and Four combines both
operations. Without options we use the 106 exact pairs. Copy counts first guesses of the pronoun
out of 212 sentences. Raw, Swap and Check count pairs resolved by the first guess, exchange and
protected exchange respectively. We give gains and losses relative to Raw for Swap ($+S,-S$)
and gains for Check ($+C$), which loses no correct pair.}
\label{tab:stories}\end{table*}""")
    (PAPER / "story-data.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, choices=(4, 8), nargs="+", default=(4, 8))
    p.add_argument("--without-probes", action="store_true")
    a = p.parse_args()
    table(a.sizes, not a.without_probes)
