"""Convert the checked reports into an explicit equal-profile comparison."""

from pathlib import Path
from statistics import mean

from . import hedge_json
from . import hedge_report as h
from .assessment import identity
from .freeze import commit, hashof, load

DOC = Path("docs/paper/binding")
LABEL = {"main": "Notes", "paraphrase": "Reworded", "prose": "Prose", "dialogue": "Dialogue"}


def report():
    lines = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule",
        r"& &\multicolumn{2}{c}{Joint}&\multicolumn{2}{c}{Correction}\\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"Size & Input & Base & Shift & Base & Shift\\\midrule",
    ]
    files = {}
    linked = []
    gain = []
    for b in h.SIZES:
        for j, c in enumerate(LABEL):
            path = h.ROOT / "test" / f"{b}-{c}.json"
            record = load(path)
            check = load(h.ROOT / "writer-check" / path.name)
            stamp = load(h.ROOT / "json-serializer.json")
            assert check["writer"] == hashof(stamp) and stamp["writer"] == identity(hedge_json.__file__)
            assert stamp["plan"] == hashof(h.definition())
            assert check["stored"] == hashof(record) and check["bytes"] == identity(str(path))
            files[path.name] = check["stored"]
            bank = record["four readers"]
            assert bank["n"] == 3 and record["recall/paired"]["n"] == 3
            d = bank["summary"]
            gain.append(100 * (d["shift_joint"] - d["raw_joint"]))
            columns = ["raw_joint", "shift_joint", "raw_corrected", "shift_corrected"]
            for field in columns:
                assert d[field] == mean(y[field] for y in bank["sources"].values())
            assert d["shift_corrected"] <= d["raw_corrected"] and d["shift_joint"] >= d["raw_joint"]
            lines.append(
                " & ".join([f"{b}B" if not j else "", LABEL[c], *[f"{100 * d[k]:.2f}" for k in columns]]) + r"\\"
            )
            linked.append(record["recall/paired"]["summary"])
        lines.append(r"\addlinespace")
    largest = 100 * max(x["changed"] for x in linked)
    diff = 100 * max(abs(x["raw_joint"] - x["shift_joint"]) for x in linked)
    assert largest < 0.07 and diff < 0.003 and round(max(gain), 2) == 0.41
    lines[-1] = r"\bottomrule\end{tabular*}"
    lines.extend(
        [
            r"\caption{Test set, three runs. Increasing agreement in the four-reader distribution can raise joint "
            r"success while reducing specific corrections (\%). Each profile has equal weight. "
            r"Table~\ref{tab:capscore} gives each episode equal weight, which affects prose.}",
            r"\label{tab:moreyes}\end{table}",
            r"The shift increases the expected joint score of the four-reader distribution by up to "
            r"0.41 points (Table~\ref{tab:moreyes}). With sampled answers from the linked recall policy it "
            r"applies much less often. At either size in each condition, fewer than 0.07\% of prompts "
            r"yield more than two distinct valid words. The absolute change in joint score stays "
            r"below 0.003 points. The two samples for the same masked question can have different supports, "
            r"so the empirical product can fall even though Eq.~\ref{eq:hedge} holds for a common distribution.",
        ]
    )
    file = DOC / "agreement-values.tex"
    file.write_text("\n".join(lines) + "\n")
    commit(
        h.ROOT / f"outcomes-{identity(__file__)[:16]}.json",
        dict(table=identity(str(file)), sources=files, code=identity(__file__)),
    )
    print("summary", largest, diff, identity(str(file)))


if __name__ == "__main__":
    report()
