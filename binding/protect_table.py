"""Typeset the controls from immutable summaries for the selected partition."""

import argparse
from pathlib import Path

from . import approval_cap as budget
from . import mic, mic_interval
from . import protect_report as guard
from .freeze import hashof, load

PAPER = Path("docs/paper/binding")
NAMES = ("Frozen", "Vanilla", "Linked", "Shuffled")


def checked(part, directory, plan):
    paths = list((directory / part).glob("summary-*.json"))
    records = [(p, load(p)) for p in paths]
    assert records
    ok = []
    for p, v in records:
        assert hashof(v)[:16] in p.name
        if v["study"] == plan:
            ok.append(v["summaries"])
    limit = 64 if part == "test" else 56
    data = max(ok, key=len)
    assert len(data) >= limit
    return data


def fmt(x):
    return f"{100 * x:.1f}"


def controls(part):
    a = checked(part, guard.ROOT, guard.study())
    b = checked(part, budget.BASE, budget.plan())
    stage = "Test" if part == "test" else "Development"
    table = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{6}{c}{Highest scoring word} & \multicolumn{6}{c}{Eight independent samples per claim}\\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
        r"Size & Reader &Base &Next & $0$ & $.1$ & $1$ & $\Delta$Yes &Base &Next & $0$ & $.1$ & $1$ & $\Delta$Yes\\",
        r"\midrule",
    ]
    for size in (4, 8):
        if size == 8:
            table.append(r"\addlinespace[3pt]")
        for idx, key in enumerate(guard.FOCUS):
            row = [f"{size}B" if not idx else "", NAMES[idx]]
            for mode in guard.MODES:
                tag = f"{size}-{mode}-main-{key}"
                p, q = a[tag], b[tag]
                assert p["seeds"] == (3 if part == "test" and (idx or mode == "draw") else 1)
                assert p["n"] * p["seeds"] == q["n"]
                x = p["metrics"]
                before = x["initial"]
                after = x["guard"]
                assert abs(q["baseline"] - before["joint"]) < 1e-9
                assert abs(q["rate"] - (after["agreed_in_error"] - before["agreed_in_error"])) < 1e-9
                curve = {v["cap"]: v["joint"] for v in q["points"]}
                assert abs(curve[1] - after["joint"]) < 1e-9
                assert abs(curve[0] - x["deny"]["joint"]) < 1e-9
                row += [fmt(before["joint"]), fmt(x["next"]["joint"])]
                row += [fmt(curve[v]) for v in (0, 0.1, 1)] + [fmt(q["rate"])]
            table.append(" & ".join(row) + r"\\")
    extra = "one training trial" if part == "dev" else "three trials for adapted readers"
    table += [
        r"\bottomrule\end{tabular*}",
        rf"\caption{{{stage} notes, {extra}. Base is the original recall policy. "
        r"Next replaces a word that fails the count check with the model's highest scoring other word. "
        r"The three numbered columns report joint success (\%) with the cap on new agreements set to "
        r"$0$, $.1$ and $1$. $\Delta$Yes is the increase in accepting a false statement at cap $1$, "
        r"in percentage points. At cap $.1$ that increase is one tenth as large. "
        r"Unfinished and malformed samples remain failures.}",
        r"\label{tab:cap}\end{table*}",
    ]
    (PAPER / "guard-numbers.tex").write_text("\n".join(table) + "\n")


def stress(part):
    stage = "Test" if part == "test" else "Development"
    table = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}\toprule",
        r"& Echo & Raw & Eq & One & Tol & 1--2 & Note\\",
        r"\midrule",
    ]
    for b in (4, 8):
        docs = load(mic.ROOT / part / f"results-{b}.json")
        for j, name in enumerate(mic.arm(b)):
            for i, c in enumerate(("neither", "both", "one")):
                z = docs[name][c]
                n = len(z["key"])
                assert n == (60 if part == "dev" else 240)
                first = f"{b}B " + ("V" if j else "F") if i == 0 else ""
                if first and (b != 4 or j):
                    table.append(r"\addlinespace[3pt]")
                items = load(mic_interval.PLACE / part / name / (c + ".json"))["outcomes"]
                assert all(items[k] == v for k, v in z["outcomes"].items())
                vals = [str(items[k]["correct"]) for k in ("plain", "count", "once", "unit", "known", "note")]
                table.append(" & ".join([first, c.title(), *vals]) + r"\\")
                print(part, b, j, c, [(k, items[k]["lost"], items[k]["turns_lost"]) for k in ("count", "once", "note")])
    table += [
        r"\bottomrule\end{tabular*}",
        rf"\caption{{{stage} episodes solved out of {n} after a microphone check repeats neither, "
        r"both or one of the words. F and V are the frozen reader and first vanilla adapter. "
        r"Eq uses equal counts and One requires a single mention. Tol allows one extra mention per word. "
        r"1--2 additionally assumes each word occurs once in the account proper. Note "
        r"excludes the known microphone sentence before counting. All readers score the complete text.}",
        r"\label{tab:microphone}\end{table}",
    ]
    (PAPER / "mic-numbers.tex").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("part", choices=("dev", "test"))
    q.add_argument("--mic", action="store_true")
    a = q.parse_args()
    controls(a.part)
    if a.mic:
        stress(a.part)
