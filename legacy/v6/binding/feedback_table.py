"""Summarize feedback identifiable to the collector across completed seeds."""

import argparse
import itertools
from pathlib import Path
from statistics import mean

from .feedback import ARMS, MODES, ROOT, TRIALS, load


def table(complete):
    lines = []
    for b, mode in itertools.product((4, 8), MODES):
        if lines:
            lines.append(r"\addlinespace[3pt]")
        for i, method in enumerate(ARMS):
            paths = [ROOT / f"{mode}-{b}-{method}-{t}.json" for t in TRIALS]
            rows = [load(p)["trace"][-1] for p in paths if complete or p.exists()]
            if not rows:
                continue
            assert all(d["known"] >= d["g_accepted"] >= d["g_mixed"] for d in rows)
            assert all(8 * d["b_any"] == d["n"] for d in rows)
            header = (str(b) + ("D" if mode == "base" else "R")) if i == 0 else ""
            values = [header, method.title(), str(len(rows))]
            for k in ("known", "g_accepted", "g_mixed"):
                values.append(f"{mean(d[k] for d in rows):.1f}")
            values.append(f"{100 * mean(d['b_informative_zero'] / d['b_any'] for d in rows):.1f}")
            lines.append(" & ".join(values) + r"\\")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    opt = parser.parse_args()
    doc = table(opt.complete)
    print(doc)
    Path("docs/paper/binding/feedback-numbers.tex").write_text(
        r"""\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrrr@{}}
\toprule
 & Schedule & $n$ & Any & Win & Mix & $Z$ (\%)\\
\midrule
"""
        + doc
        + "\n"
        + r"""\bottomrule
\end{tabular*}
"""
    )
