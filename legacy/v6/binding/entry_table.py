"""Typeset the explicitly post hoc extension from complete, verified reports."""

from argparse import ArgumentParser
from math import isclose

import numpy as np

from . import entry_generate as run
from . import entry_plan as design
from . import entry_results as study
from . import relation_table as parent
from . import retention as data
from . import retention_lock as lock
from .freeze import hashof, load

NAMES = parent.NAMES | {
    "plain": "Bulk",
    "before": "Front",
    "weave": "Move",
    "inline": "Inline",
    "both": "Two ways",
}
for m in run.WRITERS:
    if m.endswith("-rotate"):
        NAMES[m] = "Wrong " + NAMES[m[:-7]].lower()
for m in run.READERS:
    old, kind = m.rsplit("-", 1)
    NAMES[m] = NAMES[old] + (" + field" if kind == "field" else " + any")

LABELS = lock.FIRST + run.WRITERS + run.READERS
BLOCKS = [(4, "B", "4B on B"), (4, "nat", "4B on NatRel"), (8, "B", "8B on B"), (8, "nat", "8B on NatRel")]


def verify(z):
    part = z["part"]
    path = run.state.BASE / "analysis" / part / f"{hashof(z)}.json"
    assert z["code"] == data.identity(study.__file__) and z["version"] == design.verify()
    assert load(path) == z
    checks(z)
    for b in lock.SIZES:
        verify_bill(z, b)
    return hashof(z)


def verify_bill(z, b):
    checks = z["artifacts"][str(b)]
    w = checks["bill"]["write"]
    r = checks["bill"]["read"]
    nw, nr = w["overall"], r["overall"]
    n = 2 * data.COUNT[z["part"]]
    assert n == nw["histories"] == nr["histories"]
    assert 4 * nw["k"] == 4 * nr["k"] == nr["bytes"]
    assert len({w[m]["bytes"] for m in run.WRITERS}) == 1
    orig = w["plain"]
    assert set(checks["checksum"]) == set(LABELS)

    def correct(m):
        t = z["scores"][f"{b}/{m}"]
        return round((t["accuracy"] + t["retained"]) * 2 * n)

    for m in run.WRITERS:
        s = w[m]
        assert s["teacher"] - s["extra"] == orig["teacher"] and s["slots"] == nw["k"]
        assert s["n"] == 4 * n and s["correct"] == correct(m)
        assert s["seconds"] >= 0
    for m in run.READERS:
        s = r[m]
        old = m.rsplit("-", 1)[0]
        assert s["n"] == 4 * n and s["correct"] == correct(m)
        assert s["repaired"] == s["correct"] - correct(old)
        assert 0 <= s["repaired"] <= s["edits"] <= 4 * nr["affected"]
        assert s["work"] >= s["branches"] >= 0 and s["seconds"] >= 0


def checks(z):
    scores = z["scores"]
    assert set(scores) == {f"{b}/{m}" for b in lock.SIZES for m in LABELS}
    n = data.COUNT[z["part"]]
    for t in scores.values():
        for k, v in t.items():
            den = n * (1 if k == "complete" else 2 if k in ("changed", "same") else 4)
            assert 0 <= v <= 1 and isclose(v * den, round(v * den), abs_tol=1e-8)
        assert t["complete"] <= min(t["changed"], t["same"])
        assert min(t["accuracy"] - t["changed"], t["retained"] - t["same"]) >= -1e-9
    q = z["inference"]
    assert (q["pairs"], q["tests"], q["n"], q["seed"]) == (n, 36, design.SAMPLES, design.SEED)
    assert [(d["a"], d["b"]) for d in q["differences"]] == design.tests()
    for conf, ci in q["coverage"].items():
        assert isclose((1 - ci["escape"]) ** n, (1 - float(conf)) / (36 * 5))
        for diff, lim in zip(q["differences"], ci["limits"], strict=True):
            a, b = diff["a"], diff["b"]
            d = diff["mean"]
            table = diff["table"]
            assert sum(table) == n and table[2] == diff["ties"]
            assert sum(table[:2]) == diff["losses"] and sum(table[3:]) == diff["wins"]
            assert diff["constant"] == (max(table) == n)
            assert abs(d - sum((j - 2) * v for j, v in enumerate(table)) / (2 * n)) < 1e-9
            assert abs(d - scores[a]["changed"] + scores[b]["changed"]) < 1e-9
            flips = z["flips"][f"{a} over {b}"]
            f = flips["paired"]
            assert sum(f) == 2 * n and abs(d - (f[0] - f[2]) / (2 * n)) < 1e-9
            for k, v in (("affected", "accuracy"), ("unaffected", "retained")):
                f = flips[k]
                assert sum(f) == 4 * n and abs(scores[a][v] - scores[b][v] - (f[0] - f[2]) / (4 * n)) < 1e-9
            expected = (
                np.array([-1 - d, 1 - d]) * ci["escape"]
                if diff["constant"]
                else np.array([-1, 1]) * diff["sd"] * ci["critical"]
            )
            np.testing.assert_allclose(lim, np.clip(expected + d, -1, 1), atol=1e-12)
    return True


def header(n, title):
    last = 2 + 4 * n - 1
    return [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * (last - 1) + r"@{}}\toprule",
        parent.latex_row(["", *(rf"\multicolumn{{{n}}}{{c}}{{{s}}}" for b, part, s in BLOCKS)]),
        "".join(rf"\cmidrule(lr){{{i}-{i + n - 1}}}" for i in range(2, last, n)),
        parent.latex_row(["Setting", *(title * 4)]),
        r"\midrule",
    ]


def end(text, key):
    return [
        r"\bottomrule\end{tabular*}",
        r"\caption{" + text + r"}",
        r"\label{tab:slot-" + key + r"}\end{table*}",
    ]


def net(rows):
    out = header(3, ["Both", "Keep", "All"])
    for m in LABELS:
        if m in ("plain", "carry-any"):
            out.append(r"\midrule")
        if m in ("weave", "before", "both", "overlap-any", "bridge-any", "repeat-bridge-any"):
            out.append(r"\addlinespace[2pt]")
        line = [NAMES[m]]
        for b, s, _ in BLOCKS:
            t = rows[s]["scores"][f"{b}/{m}"]
            line.extend(f"{100 * t[k]:.2f}" for k in ("changed", "same", "complete"))
        out.append(parent.latex_row(line))
    out += end(
        r"""Exploratory tests on two public memory sets. Both measures the percentage of
changed questions answered correctly in both histories. Keep applies the same test to unchanged
questions. All requires all eight answers to be correct. The first block repeats the original
readers. The second varies the order or context used to write an inventory, restoring its token IDs
and order in every case. The third permits an extra inventory and one constrained decode after
a response fails a lexical check. It uses the original readers in the first block.""",
        "net",
    )
    return "\n".join(out) + "\n"


def short(name):
    return NAMES[name].replace("Reread spans", "Reread").replace(" + field", " (F)").replace(" + any", " (A)")


def comparisons(rows):
    out = header(2, [r"$\Delta$", "Interval"])
    for i, (left, right) in enumerate(design.WRITE + design.READ):
        if i == len(design.WRITE):
            out.append(r"\midrule")
        line = [short(left) + " vs. " + short(right)]
        for b, s, _ in BLOCKS:
            tests = rows[s]["inference"]
            j = design.tests().index((f"{b}/{left}", f"{b}/{right}"))
            d = tests["differences"][j]
            lo, hi = tests["coverage"]["0.975"]["limits"][j]
            star = r"^{*}" if d["constant"] else ""
            line.extend(
                ("$" + f"{d['mean'] * 100:.1f}" + "$", "$[" + f"{lo * 100:.1f},{hi * 100:.1f}" + "]" + star + "$")
            )
        out.append(parent.latex_row(line))
    out += end(
        r"""Differences in paired success on changed questions, in percentage points.
Intervals account for 36 comparisons per benchmark. They split the error budget equally
between the maximum standardized bootstrap statistic and a bound for constant contrasts ($*$).
Controlled B informed our hypotheses. The intervals do not account for this selection.
The first block tests the encoder. The second also varies the reader. F restricts the set of
alternatives to the inferred field. A permits all values. Reread uses only the selected span tokens.""",
        "compare",
    )
    return "\n".join(out) + "\n"


def resources(rows):
    out = header(3, ["Edit", "Gain", "Work"])
    for m in run.READERS:
        if not m.endswith("-any"):
            out.append(r"\addlinespace[2pt]")
        line = [NAMES[m]]
        for b, s, _ in BLOCKS:
            bill = rows[s]["artifacts"][str(b)]["bill"]["read"][m]
            line.extend([str(bill["edits"]), str(bill["repaired"]), f"{bill['work'] / bill['n']:.1f}"])
        out.append(parent.latex_row(line))
    out += end(
        r"""Cost of a constrained second chance. Edit counts replaced strings, and
Gain counts newly correct answers, among 1,600 individual answers on B and 960 on NatRel.
We check for regressions on every answer. Work is the additional number of query and
prefix tokens fed to the network per question, including questions with no edit.
This excludes offline cache reconstruction, which is shared across all methods.""",
        "cost",
    )
    return "\n".join(out) + "\n"


def check():
    rng = np.random.default_rng(999)
    rows = {}
    for s in lock.SPLITS:
        fake = {f"{b}/{m}": rng.integers(2, size=(data.COUNT[s], 2, 4)) for b in lock.SIZES for m in LABELS}
        fake["4/inline"] = fake["4/before"]
        z = study.aggregate(fake)
        z["part"] = s
        assert checks(z)
        z["artifacts"] = {
            str(b): dict(bill=dict(read={m: dict(repaired=999, edits=1000, work=20000, n=1600) for m in run.READERS}))
            for b in lock.SIZES
        }
        rows[s] = z
    for f, n in ((net, 13), (comparisons, 9), (resources, 13)):
        text = f(rows)
        for line in text.splitlines():
            if line.endswith(r"\\") and "multicolumn" not in line:
                assert len(line.split("&")) == n
        assert "label" in text and "begin{table*}" in text
    print("2 public-shaped simulations and 3 LaTeX tables passed")


def publish():
    rows = {}
    for s in lock.SPLITS:
        z = study.analyze(s)
        print("Rechecked", s, verify(z))
        rows[s] = z
        for b in lock.SIZES:
            checks = z["artifacts"][str(b)]
            print(b, "changed from sequential", checks["parity"])
            for task, bill in checks["bill"].items():
                print(task, bill["overall"])
                if task == "write":
                    for m in ("plain", "weave", "inline", "both"):
                        print(m, *(bill[m][k] / bill["overall"]["histories"] for k in ("extra", "bytes", "teacher")))
    for fn in net, comparisons, resources:
        content = fn(rows)
        (parent.PAPER / f"slot-{fn.__name__}.tex").write_text(content)
        print(fn.__name__, hashof(content))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("check", "publish"))
    choice = p.parse_args().action
    {"publish": publish, "check": check}[choice]()
