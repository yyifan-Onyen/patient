"""Check the saved score vectors and print the two-claim example in the paper."""

import argparse
from pathlib import Path
from statistics import mean

from . import ceiling_report as study
from . import freeze
from .ceiling import moments

DOC = Path("docs/paper/binding")
KINDS = (("main", "Notes"), ("paraphrase", "Reworded"), ("prose", "Accounts"), ("dialogue", "Dialogue"))
FIELDS = ("base_joint", "shift_joint", "shift_bounded", "shift_unbounded")


def load(part, b, dev):
    tag = f"{b}.json" if part == "test" else next((study.ROOT / "receipts" / part).glob(f"{b}-{dev}*.json")).name
    data = freeze.load(study.ROOT / part / tag)
    receipt = freeze.load(study.ROOT / "receipts" / part / tag)
    assert receipt["stored"] == freeze.hashof(data)
    assert receipt["writer"] == freeze.hashof(freeze.load(study.ROOT / "writer.json"))
    assert data["design"] == freeze.hashof(study.definition())
    return data


def table(part):
    label = "Development, first trial" if part == "dev" else "Held out, mean of three trials"
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}",
        r"\toprule",
        r"& & Base & \multicolumn{3}{c}{After increasing agreement}\\",
        r"\cmidrule(l){4-6}",
        r"Size & History & Joint & Joint & $F_N$ & $F_\infty$\\",
        r"\midrule",
    ]
    for b, dev in ((4, "ba925847"), (8, "02019fae")):
        if b == 8:
            lines.append(r"\addlinespace")
        data = load(part, b, dev)
        for k, (c, name) in enumerate(KINDS):
            rows = data["banks"][c]["committee"]
            assert set(rows) == ({"27"} if part == "dev" else {str(x) for x in study.TRIALS})
            for rec in rows.values():
                assert study.aggregate(rec["groups"]) == rec["summary"]
                for d in rec["groups"]:
                    assert d["base_joint"] == d["base_bounded"] == d["base_unbounded"]
            values = [mean(r["summary"][v] for r in rows.values()) for v in FIELDS]
            lines.append(
                " & ".join([str(b) + "B" if k == 0 else "", name, *(f"{100 * v:.2f}" for v in values)]) + r"\\"
            )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{" + label + r". The same four deterministic predictions underlie every column. "
            r"We integrate over the response probabilities and multiply the two history scores, in percent. "
            r"The finite bound $N$ is the number of distinct predictions, floored at two.}",
            r"\label{tab:capscore}",
            r"\end{table}",
        ]
    )
    (DOC / "ceiling-values.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[9:18]))
    print(moments(0.5, 0.5, 8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev", "test"))
    table(parser.parse_args().part)
