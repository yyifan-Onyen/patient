"""Typeset the post hoc proposal study. No fitting or gate choice."""

import argparse
from pathlib import Path

from .assessment import identity
from .nomination_replay import MISC, RULES, hashof, load, read_plan, study

HERE = Path("docs/paper/binding")
LABEL = {"always": "Mutual", "near": "Score", "sides": "Both", "never": "Guesses"}
HEADS = {"main": "Notes", "paraphrase": "Reworded", "dialogue": "Dialogue", "prose": "Prose"}


def render(part):
    stamp = hashof(read_plan(part))
    a = load(MISC / (part + "-drafts.json"))
    assert a["study"] == stamp
    bill = {part: hashof(a)}
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}\toprule",
        r" & & \multicolumn{4}{c}{Joint success} & \multicolumn{3}{c}{Prose only}\\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-9}",
        r"Model & Rule & Notes & Reworded & Dialogue & Prose & Gain [95\% interval] & False yes & False no\\\midrule",
    ]
    assert tuple(HEADS) == tuple(study.CONDITIONS)
    for b in study.SIZES:
        v = {}
        for c in study.CONDITIONS:
            r = load(MISC / part / str(b) / (c + ".json"))
            assert (r["part"], r["size"], r["c"], r["study"]) == (part, b, c, stamp)
            assert r["original"] == identity(str(study.ROOT / "report" / part / str(b) / (c + ".json")))
            bill[f"{b}-{c}"] = hashof(r)
            v[c] = r["values"]["frozen/recall"]
        prose = v["prose"]
        for i, k in enumerate(RULES):
            num = a["conditions"][k]["chosen"]["counts"]
            assert all(prose["sizes"][k][j]["episodes"] == n for j, n in num.items())
            point = prose["stats"][k]
            d = prose["deltas"][k]["never"]["joint"]
            assert abs(point["joint"] - prose["stats"]["never"]["joint"] - d["delta"]) < 1e-10
            delta = (
                "$" + f"{d['delta'] * 100:+.2f}$ $[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]$"
                if k != "never"
                else "---"
            )
            line = [f"{b}B" if i == 0 else "", LABEL[k]]
            line.extend(f"{100 * v[c]['stats'][k]['joint']:.2f}" for c in HEADS)
            line.extend([delta, f"{100 * point['false_yes']:.2f}", f"{100 * point['false_no']:.2f}"])
            lines.append(" & ".join(line) + r"\\")
        if b != study.SIZES[-1]:
            lines.append(r"\addlinespace[3pt]")
    lines.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"""\caption{Post hoc rules for accepting a reciprocal match on held-out inputs.
All four use the frozen reader and the same exchange. The last three columns concern model-written prose.
Gains are changes in joint success from Guesses in percentage points, with pointwise bootstrap intervals
over source profiles. False yes is agreement with an incorrect suggestion. False no is rejection of a
correct one. Rates are percentages.}
\label{tab:gates}\end{table*}""",
        ]
    )
    return "\n".join(lines) + "\n", hashof(bill)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("test",))
    a = p.parse_args()
    tex, stamp = render(a.part)
    (HERE / "proposal-gates.tex").write_text(tex)
    print("Inputs", stamp, "TeX", hashof(tex))
