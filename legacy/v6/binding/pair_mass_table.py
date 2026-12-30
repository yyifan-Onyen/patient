"""Report the complete exchange mixture and an exact shortcut, with ablations."""
import argparse
from pathlib import Path

from .freeze import load
from .pair_mass_study import CONDITIONS, ROOT, SIZES, TARGET, TRIALS, check, cost_summary

PAPER = Path("docs/paper/binding")
INPUTS = dict(main="Notes", paraphrase="Reworded", dialogue="Dialogue", prose="Prose")


def build(part):
    stamp = check()
    headline = "Development, first trial" if part == "dev" else "Test, three trials"
    trials = [27] if part == "dev" else list(TRIALS)
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrr@{}}\toprule",
        r"& & & \multicolumn{6}{c}{Reader on every account} & \multicolumn{4}{c}{Program first}\\",
        r"\cmidrule(lr){4-9}\cmidrule(lr){10-13}",
        r"Size & Input & $n$ & Base & Fit & One & Align & Norm & Mix & Cover & Joint & Outside & Save\\\midrule",
    ]
    for b in SIZES:
        for c in CONDITIONS:
            doc = load(ROOT / part / f"{b}-{c}.json")
            assert doc["plan"] == stamp and doc["trials"] == trials
            coverage, skip, cost = cost_summary(doc)
            s = doc["scores"]
            cols = [s[k]["joint"] for k in ("frozen", "trained", "direct", "combined", "normalized", "mix")]
            cols.extend((coverage, s[TARGET]["joint"], s[TARGET]["outside"], cost))
            out.append(" & ".join([str(b)+"B" if c == CONDITIONS[0] else "", INPUTS[c], str(doc["n"]),
                                   *(f"{100*x:.1f}" for x in cols)]) + r"\\")
            print(part, b, c, s[TARGET]["per_seed"], "skipped final check", round(100*skip, 2),
                  "relative reduction", round(100*cost, 2))
        out.append(r"\addlinespace[.4em]")
    out[-1] = r"\bottomrule\end{tabular*}"
    out.extend([
        r"\caption{"+headline+r". All scores in percent. Base and Fit exchange their own top two words. "
        "One adds their original prefix weights without an exchange. Align adds both margins when the two pairs "
        "agree and otherwise keeps the fitted reader's first choice. Norm divides each pair's orientation weights "
        "by their sum. Mix uses the raw weights. All six report joint success. We also use the program first, "
        "backed by Mix. Cover is the share of histories handled by the program. Outside measures returned words "
        "outside the two reference options. Save is the share of the four readings that can be skipped.}",
        r"\label{tab:mass}\end{table*}",
    ])
    (PAPER / "mass-values.tex").write_text("\n".join(out)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["dev", "test"])
    build(cli.parse_args().part)
