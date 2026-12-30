"""Regenerate the sensitivity table from the frozen regrading run."""
import argparse
from pathlib import Path

from .freeze import load, verified
from .reading_audit import PAIRS, ROOT, SIZES, bind

LABELS = ("Direct", "Recall", "Vanilla", "Frozen")
PAPER = Path("docs/paper/binding")


def code(value):
    return r"$\infty$" if value is None else str(value)


def report(part):
    if part == "test":
        assert verified(("core",))
    d = load(ROOT / (part+".json"))
    assert d["plan"] == bind()
    head = "Development" if part == "dev" else "Test"
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule",
        r"Size & Contrast & Gap & Min. & Ep. & Prof.\\\midrule",
    ]
    n = set()
    for b in SIZES:
        for label, pair in zip(LABELS, PAIRS, strict=True):
            z = d["results"][str(b)][" vs ".join(pair)]["results"]
            ep, prof = z["episode"], z["profile"]
            n.add(ep["n"])
            assert ep["n"] == 4*prof["n"]
            low = ep["envelope"][ep["n"]//20][0]
            lines.append(" & ".join([
                str(b)+"B" if label == LABELS[0] else "", label,
                f'{100*ep["value"]:.2f}', f"{100*low:.2f}",
                code(ep["first_erasure"]), code(prof["first_erasure"]),
            ])+r"\\")
        lines.append(r"\midrule")
    total, = n
    lines[-1] = r"\bottomrule\end{tabular*}"
    lines.extend([
        r"\caption{"+head+f" gaps in joint success (points) on {total} episodes. "
        "Direct and Recall compare paired with shuffled practice. Vanilla and Frozen compare recall "
        "with direct verification. Min. is the smallest attainable gap after exchanging at most "
        f"{total//20} episode assignments. The last two columns give the fewest episodes "
        "or profiles needed to make the gap nonpositive. "
        r"$\infty$ means that no allowed choice suffices.}",
        r"\label{tab:reference-change}\end{table}",
    ])
    (PAPER / "assignment-values.tex").write_text("\n".join(lines)+"\n")
    print(part, "n =", total, len(SIZES)*len(PAIRS), "comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    report(p.parse_args().split)
