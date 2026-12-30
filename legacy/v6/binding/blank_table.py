"""Tables for the selective reader, with each diagnostic's actual denominators."""

import argparse

from .blank_replay import JOIN
from .blank_study import ROOT, locked
from .freeze import SIZES, load, verified
from .plots import PAPER
from .transpose import CONDITIONS

LABEL = {"main": "Notes", "paraphrase": "Reworded", "dialogue": "Dialogue", "prose": "Prose"}


def checked(p):
    obj = load(p)
    assert obj["study"] == locked()
    return obj


def fraction(v):
    return str(v["scores"]["solved"]) + "/" + str(v["scores"]["complete"])


def answer(wordings):
    a = [r"\begin{table}[t]\centering\small", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
         r"Input & $n$ & Original & Lead-in & Bare \\\midrule"]
    for part in wordings:
        if len(wordings) > 1:
            a += [r"\multicolumn{5}{@{}l}{\emph{" + ("Development" if part == "dev" else "Test") + r"}}\\"]
        for c in CONDITIONS:
            tab = checked(ROOT / part / f"question-{c}.json")["table"]
            line = [LABEL[c], str(tab["select"]["n"])] + [fraction(tab[k]) for k in ("select", "lead", "bare")]
            a.append(" & ".join(line) + r"\\")
        if part != wordings[-1]:
            a += [r"\midrule"]
    a += [r"\bottomrule\end{tabular*}",
          r"\caption{A change in question wording. Each entry gives episodes solved over episodes attempted "
          r"on both histories by the program alone. A zero denominator means it never answered both. "
          r"Lead-in prepends a fixed phrase. Bare removes that phrase if present and a final period. "
          r"The same rule is learned in all six surveys.}",
          r"\label{tab:question-scope}\end{table}"]
    return "\n".join(a) + "\n"


def table():
    out = [r"\begin{table*}[t]\centering\small", r"\setlength{\tabcolsep}{2pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
           r"Size & Input & Paired & Select & Diff. & 95\% interval & Frozen & Shuffled & Strict & Context\\\midrule"]
    for b in SIZES:
        if b == 8:
            out += [r"\addlinespace[.35em]"]
        for c in CONDITIONS:
            raw = checked(ROOT / "test" / f"{b}-{c}.json")
            s = raw["summary"]
            v = raw["comparisons"]["recall/paired"]

            def point(k, data=s):
                return f"{100 * data[k]['joint']:.1f}"

            lo, hi = (100 * x for x in v["interval"])
            suffix = ["select+frozen/recall", "select+recall/shuffle", "strict+recall/paired", "context+recall/paired"]
            row = [f"{b}B" if c == CONDITIONS[0] else "", LABEL[c], point("recall/paired"), point(JOIN),
                   f"{100*v['delta']:+.2f}", f"$[{lo:+.2f},{hi:+.2f}]$", *map(point, suffix)]
            out.append(" & ".join(row) + r"\\")
    out.extend([r"\bottomrule\end{tabular*}",
                r"\caption{Test joint success (\%). Select adds a program trained on the same survey to paired "
                r"recall. Differences are in percentage points relative to paired recall alone. Intervals resample "
                r"profiles, holding three trials fixed. Frozen and Shuffled change the fallback. Strict and Context "
                r"change the program while retaining the paired fallback.}",
                r"\label{tab:selective-results}\end{table*}"])
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=("dev", "test"))
    args = cli.parse_args()
    full = args.split == "test"
    if full:
        assert verified(("core", "transfer"))
        (PAPER / "selective-results.tex").write_text(table())
    (PAPER / "question-scope.tex").write_text(answer(("dev", "test") if full else ("dev",)))
