"""Check matching diagnostics before rendering the fixed comparison list."""

import argparse
import math
from pathlib import Path

from . import analysis
from . import draw_pairs as m
from .freeze import hashof, load

CAPTIONS = [
    "Linked vs. shuffled",
    "Same, recall",
    "Recall vs. direct, vanilla",
    "Same, frozen",
    "Linked vs. vanilla",
    "Same, recall",
]


def build(part):
    analysis.verify_holdout(part)
    plan = m.definition()
    assert load(m.ROOT / "design.json") == plan
    book = {}
    for b in m.SIZES:
        doc = load(m.ROOT / part / f"{b}.json")
        assert doc["signature"] == hashof(plan)
        assert doc["n_seeds"] == len(m.seed_rows(part))
        book[b] = doc["results"]
    out = [
        r"\begin{table}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule",
        r"Comparison & Paired & Indep. & Sum\\\midrule",
    ]
    for b in m.SIZES:
        out.append(r"\multicolumn{4}{@{}l}{\emph{" + str(b) + r"B}}\\")
        for label, pair in zip(CAPTIONS, m.PAIRS, strict=True):
            sample = book[b][" vs ".join(pair)]
            z = sample["overall"]
            assert z["estimates"] * m.K * 4 == doc["n_seeds"]
            assert z["positive"] + z["negative"] + z["zero"] == z["estimates"]
            for k in ("x", "y", "cross", "difference", "upper", "lower"):
                assert z["sums"][k] == sum(v["sums"][k] for v in sample["per_seed"])
            assert math.isclose(z["mc_se"] ** 2, z["sums"]["difference"] / z["denominator"], abs_tol=1.0e-15)
            out.append(
                label + " & " + " & ".join(f"{100 * z[t]:.3f}" for t in ("mc_se", "independent_se", "sum_se")) + r"\\"
            )
            print(part, b, pair, z["estimates"], z["positive"], z["negative"], z["mc_se"], flush=True)
        out.append(r"\midrule")
    title = "development" if part == "dev" else "evaluation"
    out[-1] = r"\bottomrule\end{tabular*}"
    out += [
        r"\caption{Conditional generation standard errors in percentage points on the "
        + title
        + r" split. Paired retains the common draw indices across methods. "
        r"Indep.\ sets the estimated covariance to zero. Sum adds the two separate standard errors. "
        r"Rows use direct verification unless indicated. A zero can result from a constant sample.}",
        r"\label{tab:common-rng}\end{table}",
    ]
    Path("docs/paper/binding/draw-errors.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("dev", "test"))
    build(cli.parse_args().part)
