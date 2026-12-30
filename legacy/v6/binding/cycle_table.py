"""Print the complete comparison, with all decreases and sampling intervals."""

import argparse
from pathlib import Path

from . import correction_graph as graph
from . import cycle_reader as trial
from . import freeze
from .assessment import identity

HERE = Path("docs/paper/binding")
LABEL = dict(read="One", pool="Pool", reciprocal="Geometric", project="Project", unlocked="Free")


def table(part, sizes):
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrcrr@{}}\toprule",
        r"Size & Reader & Rule & Joint & Corr. & False & $\Delta$ & 95\% interval & Lost pairs & Lost corr.\\\midrule",
    ]
    n = 0
    for b in sizes:
        for arm in trial.READERS:
            name = trial.label(b, arm)
            results = freeze.load(trial.ROOT / "report" / part / (name + ".json"))
            assert results["parent"] == identity(str(trial.destination(b, arm, part)))
            assert n in (0, results["n"])
            n = results["n"]
            if len(lines) > 4:
                lines.append(r"\addlinespace[3pt]")
            for k in graph.POLICIES:
                x = results["metrics"][k]
                data = x["delta_joint"]
                ref = k == "read"
                active = arm == "frozen"
                row = [
                    str(b) + "B" if ref and active else "",
                    ("Frozen" if active else "Vanilla") if ref else "",
                    LABEL[k],
                    *[f"{100 * x[t]:.2f}" for t in ("joint", "corrected", "agreement_error")],
                    "--" if ref else f"{100 * data['delta']:+.3f}",
                    "--" if ref else f"[{100 * data['lo']:+.3f}, {100 * data['hi']:+.3f}]",
                    "--" if ref else f"{x['declines']:,}",
                    "--" if ref else f"{x['lost_corrections']:,}",
                ]
                lines.append(" & ".join(row) + r"\\")
                if not ref:
                    print(part, name, k, row[3], row[6], row[7], row[8], row[9])
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{" + ("Development" if part == "dev" else "Held-out") + r" records with three quoted values. "
            r"Expected joint success, specific correction and mistaken agreement are percentages. "
            r"$\Delta$ is the joint gain over One in points, with a 95\% interval over sources. "
            r"The last two columns count decreases in success probability exceeding $10^{-8}$ among "
            + f"{n:,} pairs of histories and {2 * n:,} individual corrections. "
            r"Only Free can alter agreement. Vanilla uses the first ordinary recall run.}",
            r"\label{tab:edges}\end{table*}",
        ]
    )
    (HERE / "cycle-counts.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=trial.PARTS)
    parser.add_argument("--sizes", type=int, nargs="+", choices=trial.SIZES, default=trial.SIZES)
    options = parser.parse_args()
    table(options.part, options.sizes)
