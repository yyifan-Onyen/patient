"""Results per condition. Count actual top-one queries under short circuiting."""

import argparse
from pathlib import Path

from . import freeze
from .only_claim import ROOT, plan
from .transpose import CONDITIONS, SIZES
from .witness import PARTITIONS


def report(part):
    d = freeze.load(ROOT / f"{part}.json")
    assert d["study"] == freeze.hashof(plan())
    groups = ("original", "hidden", "conditional", "deny")
    names = ("Notes", "Reworded", "Dialogue", "Accounts")
    v = [
        r"""\begin{table*}[t]\centering\small
\setlength{\tabcolsep}{2.6pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}
\toprule
 & &\multicolumn{4}{c}{Joint success (\%)} & \multicolumn{3}{c}{Extra questions} &
 \multicolumn{3}{c}{Spoiled replies (\%)} &\multicolumn{2}{c}{False yes (\%)}\\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(l){13-14}
Input & Reader & Raw & All & One & Deny & All & One & Deny & All & One & Deny & Raw & Deny \\
\midrule"""
    ]
    for label, c in zip(names, CONDITIONS, strict=True):
        for b in SIZES:
            for model in PARTITIONS:
                row = d["results"][f"{b}-{model}-{c}"]["summary"]
                values = [label if b == 4 and model == "frozen" else "", f"{b}B " + model]
                for metric, keys in (
                    ("joint", groups),
                    ("probes", groups[1:]),
                    ("spoiled", groups[1:]),
                    ("false_yes", ("original", "deny")),
                ):
                    for k in keys:
                        x = row[k][metric]
                        values.append(f"{x:.2f}" if metric == "probes" else f"{x * 100:.1f}")
                v.append(" & ".join(values) + r"\\")
        v.append(r"\addlinespace[2pt]")
    v[-1] = r"""\bottomrule
\end{tabular*}
\caption{SAMPLE data, frozen and first vanilla recall adapter (seed 27). Raw is the first word. All
ignores the proposal when searching for a witness. One restricts the search on denials to the
single possible partner. Deny adds a veto against editing any agreement. We count extra top-one
requests per conversation beyond computing the proposed exchange, stopping at the first witness.
Spoiled is the fraction of all replies that were correct and became wrong. False yes is conditional
on an incorrect suggestion.}
\label{tab:claim-certificate}
\end{table*}""".replace("SAMPLE", "Development" if part == "dev" else "Test")
    (Path("docs/paper/binding") / "claim-cost.tex").write_text("\n".join(v) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    report(p.parse_args().part)
