"""Independently check every design-level margin before typesetting the comparison."""

import argparse
import math
from itertools import product
from pathlib import Path

import numpy as np

from . import memo_tests as tests
from .assessment import identity
from .freeze import commit, hashof, load

met = tests.met
study = met.study
policy = met.policy
PAPER = Path("docs/paper/binding")
ENDPOINTS = policy.MEASURES
METHOD = met.PRIMARY
PANEL = {
    "joint": "Together",
    "vote": "Four votes",
    "balanced/plain": "Separate",
    "balanced/transposed": "Exchange",
    "balanced/independent": "Shared list",
    "balanced/distinct": "Distinct",
    "balanced/first_pair": "First pair",
    "balanced/exact": "Exact",
    "once/protected": "One trust query",
    "lexical/protected": "Lexical trust",
}
EXTRA = {
    "balanced/near": "Proximity",
    "balanced/lexicon": "Task lexicon",
    "start/protected": "First name",
    "last/protected": "Last name",
    "balanced/contrast": "Contrast",
}
assert tuple(PANEL) == policy.CONTRASTS


def read_one(path):
    (file,) = path.glob("*.json")
    data = load(file)
    assert file.stem == hashof(data)
    return data


def records(part):
    doc = read_one(tests.FOLDER / part)
    assert doc["implementation"] == identity(tests.__file__) and doc["plan"] == study.lock()
    raw = {}
    for b, view in product(study.SIZES, study.VIEWS):
        v = read_one(met.ROOT / part / str(b) / view)
        x = v["meta"]
        assert (x["b"], x["view"], x["split"]) == (b, view, part)
        assert x["code"] == identity(met.__file__) and x["design"] == doc["plan"]
        assert x["columns"] == list(met.METHODS)
        if view == study.MAIN:
            assert hashof(v) == doc["records"][str(b)]
        raw[b, view] = v
    return doc, raw


def flags(data, key):
    return np.asarray(data["subjects"][key]["success"], dtype=np.int8)


def exact(win, loss):
    n = win + loss
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(win, loss) + 1)) / 2**n)


def validate(part, doc, raw):
    fam, people = met.split_source(part)
    source = met.from_writer(part)
    n = len(people)
    assert n == doc["size"] and doc["seed"] == study.SEED and doc["n"] == 20000
    for row in raw.values():
        assert people == row["meta"]["subjects"]
        for k in met.SETS:
            a = flags(row, k)
            assert a.shape == (n, 85) and set(np.unique(a)) <= {0, 1}
            if k == "both-orders":
                u, v = met.ORDERED
                assert np.array_equal(a, flags(row, u) & flags(row, v))
            for j, key in enumerate(met.METHODS):
                data = row["stats"][k]["rates"][key]
                assert a[:, j].sum() == data["n"] == sum(data["family"].values())
                assert abs(data["n"] - n * data["complete"]) < 1.0e-9
                for label, count in data["family"].items():
                    assert count == int(a[fam == label, j].sum())
                if k != "literal":
                    assert abs(data["wrote"] * n - (a[:, j] * source[k]).sum()) < 1.0e-9
                if "/" in key:
                    assert abs((data["aligned"] + data["double"]) * n - data["n"]) < 1.0e-10
            assert row["stats"][k]["writer"] == int(source[k].sum())
            for t in met.read.TRUST:
                earlier = a[:, met.METHODS.index(t + "/first_pair")]
                later = a[:, met.METHODS.index(t + "/protected")]
                win, loss = row["subjects"][k]["regressions"][t]
                assert int((later > earlier).sum()) == win and int((later < earlier).sum()) == loss
    results = {}
    ps = []
    assert len(doc["contrasts"]) == 40
    for cfg, r in zip(tests.FAMILY, doc["contrasts"], strict=True):
        b, k, label = cfg
        assert (r["size"], r["endpoint"], r["control"]) == cfg
        a = flags(raw[b, "word"], k)
        delta = a[:, met.METHODS.index(METHOD)] - a[:, met.METHODS.index(label)]
        assert r["wins"] == int(sum(delta == 1)) and r["losses"] == int(sum(delta == -1))
        assert abs(r["avg"] - delta.mean()) < 1.0e-13
        val = exact(r["wins"], r["losses"])
        assert math.isclose(val, r["p"], abs_tol=1.0e-200, rel_tol=1.0e-11)
        ps.append(val)
        assert bool(r["flat"]) == all(np.ptp(delta[fam == f]) == 0 for f in met.m.FAMILIES)
        assert abs(r["interval"][0] - max(-1.0, r["avg"] - doc["cutoff"] * r["se"])) < 1.0e-12
        assert abs(r["interval"][1] - min(1.0, r["avg"] + doc["cutoff"] * r["se"])) < 1.0e-12
        results[cfg] = r
    for p, v in zip(ps, results.values(), strict=True):
        q = min(1.0, max(s * sum(t >= s for t in ps) for s in ps if s <= p))
        assert math.isclose(v["adjusted"], q, rel_tol=1.0e-10, abs_tol=1.0e-225)
    return results


def number(x):
    if abs(x) < 0.0005:
        return "0.0"
    return f"{x:+.1%}".rstrip("%")


def row(values):
    return " & ".join(map(str, values)) + r"\\"


def bar(b, k, v, raw, tests_by_key):
    score = raw[b, "word"]["stats"][k]["rates"][v]["n"]
    if v not in PANEL:
        return [str(score), "---", "---", "---"]
    x = tests_by_key[b, k, v]
    low, hi = x["interval"]
    marker = "^{*}" if x["adjusted"] < 0.05 else ""
    interval = rf"\left[{number(low)},{number(hi)}\right]" if not x["flat"] else r"\text{constant}"
    return [str(score), f"{x['wins']}/{x['losses']}", f"${number(x['avg'])}{marker}$", f"${interval}$"]


def table(doc, raw, results):
    out = [
        r"""\begin{table*}[tp]\centering\small
\setlength{\tabcolsep}{2.4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}
\toprule
& & \multicolumn{4}{c}{One statement $(8)$} & \multicolumn{4}{c}{Both orders $(16)$}\\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
Size & Reader & Solved & $+/-$ & $\Delta$ & 95\% interval & Solved & $+/-$ & $\Delta$ & 95\% interval\\
\midrule"""
    ]
    for b in study.SIZES:
        if b != 4:
            out.append(r"\midrule")
        for i, (v, title) in enumerate(({METHOD: r"\textbf{Protected}"} | PANEL).items()):
            if v in ("joint", "balanced/plain", "once/protected"):
                out.append(r"\addlinespace[1.5pt]")
            details = []
            for k in ENDPOINTS:
                details.extend(bar(b, k, v, raw, results))
            out.append(row([f"{b}B" if not i else "", title, *details]))
    guard = doc["guard"] * 100
    out.append(
        r"""\bottomrule\end{tabular*}
\caption{Two conflicting recordings. Each reader attempts 640 designs.
The numbers in parentheses give the replies required per design.
For each control we list wins and losses of Protected, its advantage in points
and the simultaneous interval across all forty comparisons.
An asterisk marks a two-sided paired test with Holm-adjusted $p<.05$.
Constant indicates no within-family variation, so a bootstrap band is uninformative.
A distribution-free simultaneous bound extends """
        + f"{guard:.1f}"
        + r""" points either way for every contrast under independent design sampling.}
\label{tab:memo-controls}
\end{table*}"""
    )
    return "\n".join(out) + "\n"


def diagnose(raw):
    out = [
        r"""\begin{table}[tb]\centering\small
\setlength{\tabcolsep}{2.6pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
& \multicolumn{2}{c}{4B} & \multicolumn{2}{c}{8B}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Rule & One & Both & One & Both\\
\midrule"""
    ]
    for v, title in EXTRA.items():
        out.append(
            row([title, *[raw[b, "word"]["stats"][k]["rates"][v]["n"] for b, k in product(study.SIZES, ENDPOINTS)]])
        )
    out.append(r"\midrule")
    for v, title in ((METHOD, "Protected, copy"), ("joint", "Together, copy")):
        out.append(
            row([title, *[raw[b, "copy"]["stats"][k]["rates"][v]["n"] for b, k in product(study.SIZES, ENDPOINTS)]])
        )
    out.append(r"""\bottomrule\end{tabular*}
\caption{Selected diagnostic controls on all 640 designs. The task lexicon uses
the generator's complete role and value lists. The copy prompt includes
the preceding words from the sentence with a blank. These comparisons are descriptive.}
\label{tab:memo-checks}
\end{table}""")
    return "\n".join(out) + "\n"


def render(part):
    doc, inputs = records(part)
    results = validate(part, doc, inputs)
    tables = {"memo-controls": table(doc, inputs, results), "memo-checks": diagnose(inputs)}
    for b in study.SIZES:
        x = inputs[b, "word"]
        for k in ENDPOINTS:
            base = x["stats"][k]
            prop = base["rates"][METHOD]
            print(
                b,
                k,
                prop["n"],
                base["writer"],
                round(base["n"] * prop["wrote"]),
                prop["family"],
                x["subjects"][k]["regressions"]["balanced"],
                round(prop["double"] * base["n"]),
            )
            print("Costs", x["cost"]["online"]["authored"] if k == "authored" else x["cost"]["unique"])
    if part == "test":
        for name, body in tables.items():
            (PAPER / (name + ".tex")).write_text(body)
    doc = dict(
        study=hashof(doc),
        files={f"{b}-{k}": hashof(x) for (b, k), x in inputs.items()},
        script=identity(__file__),
        texts={k: hashof(v) for k, v in tables.items()},
    )
    commit(study.ROOT / "display" / part / (hashof(doc) + ".json"), doc)
    print("Verified", len(results), len(inputs) * len(met.SETS) * len(met.METHODS), hashof(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    render(p.parse_args().part)
