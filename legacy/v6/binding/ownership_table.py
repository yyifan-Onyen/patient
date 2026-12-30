"""Summarize correctness on all crossed claims at two levels of granularity."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from .freeze import hashof, load
from .path_scope import FORMS, LEARNERS, ROOT, SCENES, SIZES, source, validated

PAPER = Path("docs/paper/binding")
NAMES = dict(frozen="Frozen", vanilla="Vanilla", paired="Linked", shuffle="Shuffled")


def checked(part, b):
    plan = validated()
    study = load(ROOT / part / f"scope-{b}.json")
    program = load(ROOT / part / f"scope-program-{b}.json")
    assert study["plan"] == program["plan"] == hashof(plan)
    n = len(source(part)) // 4
    assert n == len(set(x["source"] for x in source(part)))
    assert set(study["cases"]) == {"-".join(map(str, k)) for k in SCENES}
    for form in FORMS:
        for m, d in study["overall"][form].items():
            if m in program["overall"][form]:
                assert d == program["overall"][form][m]
            cases = [a[m] for k, a in study["cases"].items() if k.startswith(form + "-")]
            t = np.array([v["episodes"] for v in cases])
            assert t.shape == (4, n) and np.isin(t, (0, 1)).all()
            assert d["n"] == n and d["solved"] == int(t.prod(0).sum())
            assert np.isclose(d["episode"], t.mean())
            assert np.isclose(d["fraction"], np.mean([v["individual"] for v in cases]))
            assert 0 <= d["all"] <= d["episode"] + 1e-12 <= d["fraction"] + 2e-12
            for case in cases:
                assert np.isclose(case["individual"] * 4 * n, round(case["individual"] * 4 * n))
    return study["overall"], n


def coverage(part):
    from .path_kernel import alternative
    from .path_reader import identify
    from .path_scope import public
    from .path_vote import mine
    from .transfer import observed

    rows = source(part)
    total = 0
    for scene in SCENES:
        for doc, row in zip(public(part, *scene), rows, strict=True):
            claim = observed(row["turn"])[1]
            pair = identify(doc, claim)
            original = alternative(mine(doc.history), doc.query, claim)[0]
            assert len(original) == 2 and set(original) <= set(doc.candidates())
            assert set(pair) == set(row["choices"]) == set(original)
            total += 1
    assert total == 12 * len(rows)
    print(part, total, "candidate pairs exactly recovered")


def display(part):
    coverage(part)
    rows = [
        r"\begin{table}[t]\small\centering\setlength{\tabcolsep}{1.7pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
        r" & \multicolumn{2}{c}{Separate} & \multicolumn{2}{c}{Joined} & \multicolumn{2}{c}{Reference}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"Model & Hit & All & Hit & All & Hit & All\\\midrule",
    ]
    assert FORMS == ("separate", "together", "reference")
    for b in SIZES:
        summary, n = checked(part, b)
        rows.append(r"\multicolumn{7}{@{}l}{\emph{" + str(b) + r"B}}\\")
        for m, variant in itertools.product(LEARNERS, ("first", "contrast")):
            key = f"{m}_{variant}"
            name = NAMES[m] if variant == "first" else r"\quad exchange"
            row = [name]
            for form in FORMS:
                d = summary[form][key]
                row.extend([f"{100 * d['fraction']:.1f}", str(d["solved"])])
            rows.append(" & ".join(row) + r"\\")
        if b == 4:
            rows.append(r"\addlinespace")
    rows.append(r"\bottomrule\end{tabular*}")
    rows.append(
        r"\caption{Speaker attribution on "
        + str(n)
        + r" sources. Hit is the percentage of correct answers. All counts sources with 16 correct answers "
        r"under every assignment of speaker, error, history and claim. "
        r"Each model scores two candidates. The indented row also scores the account after exchanging the words. "
        r"All trained models here use seed 27 and a masked query.}"
    )
    rows.append(r"\label{tab:owners}\end{table}")
    (PAPER / "ownership-details.tex").write_text("\n".join(rows) + "\n")
    print(part, hashof(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("dev", "test"))
    display(ap.parse_args().part)
