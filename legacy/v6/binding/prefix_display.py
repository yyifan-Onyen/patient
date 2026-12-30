"""Audit secondary pair counts and publish the two statement checks."""

import argparse
import math

import numpy as np

from . import memo_bounds as bounds
from . import memo_display as first
from . import prefix_score as second
from .assessment import identity
from .freeze import hashof, load

stud = first.study
regs = bounds.protocol
policy, met, px = second.policy, second.met, second.px
SIZES = stud.SIZES
FAMILIES = met.m.FAMILIES
PRIMARY = met.PRIMARY
NAMES = {PRIMARY: r"\textbf{Protected}", **first.PANEL, **first.EXTRA}


def audit(b, part):
    path = second.ROOT / part / f"{b}.json"
    doc = load(path)
    families, names = met.split_source(part)
    assert doc["part"] == part and doc["size"] == b and doc["subjects"] == names
    assert doc["columns"] == list(met.METHODS) and doc["plan"] == second.registration()
    rows = doc["summary"]
    flags = second.flags(part)
    assert set(rows) == set(doc["success"]) == set(flags)
    y = {k: np.asarray(v, dtype=np.int8) for k, v in doc["success"].items()}
    n = len(names)
    for k, table in rows.items():
        ok = y[k]
        assert ok.shape == (n, len(met.METHODS)) and np.isin(ok, (0, 1)).all()
        assert flags[k].tolist() == doc["valid"][k]
        assert table["n"] == n and table["writer"] == flags[k].sum()
        if k in second.PAIRS:
            left, right = second.PAIRS[k]
            assert np.array_equal(ok, y[left] & y[right])
        for j, name in enumerate(met.METHODS):
            q = ok[:, j]
            v = table["rates"][name]
            assert v["n"] == q.sum() == sum(v["family"].values())
            assert abs(n * v["complete"] - q.sum()) < 1.0e-10
            assert abs(n * v["wrote"] - q[flags[k]].sum()) < 1.0e-10
            assert v["family"] == {domain: q[families == domain].sum() for domain in FAMILIES}
            if "/" in name:
                assert abs(n * (v["aligned"] + v["double"]) - v["n"]) < 1.0e-10
        for t in met.read.TRUST:
            a = ok[:, met.METHODS.index(t + "/protected")]
            c = ok[:, met.METHODS.index(t + "/first_pair")]
            assert doc["certified"][k][t] == [int(sum(a > c)), int(sum(a < c))]
            assert (a >= c).all()
    primary = met.METHODS.index(PRIMARY)
    for k in second.PAIRS:
        x = rows[k]
        subset = flags[k]
        print(
            part,
            b,
            k,
            x["writer"],
            x["counts"]["right"]["balanced"],
            x["counts"]["factual"]["protected"],
            x["rates"][PRIMARY]["n"],
            round(n * x["rates"][PRIMARY]["double"]),
            int(y[k][subset, primary].sum()),
        )
    return rows, flags, y, identity(str(path))


def check_intervals(method, doc, tests):
    report = first.read_one(regs.ROOT / "checked" / method)
    assert report["plan"] == regs.verify()
    assert report["script"] == identity(bounds.__file__)
    assert report["input"] == hashof(doc)
    assert len(report["rates"]) == 4 and len(report["compared"]) == len(tests) == 40
    for (b, k, v), test in tests.items():
        key = f"{b}/{k}/{v}"
        c = report["compared"][key]
        assert c["wins"] == test["wins"] and c["losses"] == test["losses"]
        assert c["interval"] == bounds.contrast(c["wins"], c["losses"], 640)
    return report


def recover(part):
    data = {b: audit(b, part) for b in SIZES}
    doc = load(second.ROOT / part / "contrasts.json")
    assert doc["source"] == {str(b): rec[-1] for b, rec in data.items()}
    assert doc["plan"] == second.registration() and doc["part"] == part
    tests = doc["result"]
    n = tests["size"]
    groups = met.split_source(part)[0]
    config = load(second.ROOT / "plan.json")
    assert tests["n"] == config["bootstrap"] and tests["seed"] == config["seed"]
    res = {}
    ps = []
    for item, t in zip(second.FAMILY, tests["contrasts"], strict=True):
        b, k, v = item
        assert item == (t["size"], t["endpoint"], t["control"])
        m = data[b][2][k]
        change = m[:, met.METHODS.index(PRIMARY)] - m[:, met.METHODS.index(v)]
        assert n == len(m) and t["wins"] == sum(change > 0) and t["losses"] == sum(change < 0)
        assert t["ties"] == sum(change == 0)
        assert t["differences"] == {g: int(change[groups == g].sum()) for g in FAMILIES}
        assert math.isclose(t["avg"], change.mean(), abs_tol=1.0e-12)
        p = first.exact(t["wins"], t["losses"])
        assert math.isclose(p, t["p"], rel_tol=1.0e-10, abs_tol=1.0e-211)
        ps.append(p)
        assert bool(t["flat"]) == all(np.ptp(change[groups == g]) == 0 for g in FAMILIES)
        radius = tests["cutoff"] * t["se"]
        np.testing.assert_allclose(t["interval"], [max(-1, t["avg"] - radius), min(1, t["avg"] + radius)], atol=1.0e-12)
        res[item] = t
    for p, t in zip(ps, res.values(), strict=True):
        holm = min(1.0, max(r * sum(q >= r for q in ps) for r in ps if r <= p))
        assert math.isclose(t["adjusted"], holm, rel_tol=1.0e-10, abs_tol=1.0e-211)
    return doc, data, res


def compare(data, res):
    out = [
        r"""\begin{table*}[tp]\centering\small
\setlength{\tabcolsep}{2.3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}
\toprule
& \multicolumn{5}{c}{4B} & \multicolumn{5}{c}{8B}\\
\cmidrule(lr){2-6}\cmidrule(l){7-11}
& \multicolumn{3}{c}{Two prefixes} & \multicolumn{2}{c}{Scripts}
& \multicolumn{3}{c}{Two prefixes} & \multicolumn{2}{c}{Scripts}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}
Reader & All & Wrote & $+/-$ & All & $+/-$ & All & Wrote & $+/-$ & All & $+/-$\\
\midrule"""
    ]
    for method, title in NAMES.items():
        if method in ("joint", "balanced/plain", "once/protected", "balanced/near"):
            out.append(r"\midrule" if method == "balanced/near" else r"\addlinespace[1.5pt]")
        cells = [title]
        for b in SIZES:
            for k in second.PAIRS:
                a = data[b][0][k]
                results = a["rates"][method]
                cells.append(results["n"])
                if k == "prefix":
                    assert a["writer"] == 490
                    cells.append(round(results["wrote"] * a["n"]))
                if method in first.PANEL:
                    r = res[b, k, method]
                    mark = "^{*}" if r["adjusted"] < 0.05 else ""
                    cells.append("$" + f"{r['wins']}/{r['losses']}{mark}$")
                else:
                    cells.append("---")
        out.append(first.row(cells))
    out.append(r"""\bottomrule\end{tabular*}
\caption{Rewording the endorsement. Each count requires sixteen correct replies.
All includes 640 designs with the prespecified fallback. Wrote counts only the 490
for which both recordings and both endorsements came from writer text.
Scripts maintain or retract an earlier statement. Wins and losses compare Protected
to the indicated reader on all 640 designs, with $^*$ for Holm-adjusted $p<.05$
in this separate family of forty tests. Rows below the rule are descriptive.}
\label{tab:prefix-record}
\end{table*}""")
    return "\n".join(out) + "\n"


def finite(reports, matrices):
    out = [
        r"""\begin{table*}[tb]\centering\small
\setlength{\tabcolsep}{2.4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}
\toprule
& & \multicolumn{2}{c}{Protected} & \multicolumn{4}{c}{Advantage of Protected (points)}\\
\cmidrule(lr){3-4}\cmidrule(l){5-8}
Size & Statement & Solved & Interval (\%) & Separate & First pair & Exact & One trust query\\
\midrule"""
    ]
    headings = ("Original", "Both orders", "Two prefixes", "Scripts")
    for b in SIZES:
        if b == 8:
            out.append(r"\midrule")
        for position, ((method, k), title) in enumerate(zip(matrices, headings, strict=True)):
            prefix = f"{b}/{k}"
            x = reports[method]
            r = x["rates"][prefix]
            complete = matrices[method, k][b][:, met.METHODS.index(PRIMARY)]
            assert r["n"] == int(complete.sum()) and list(bounds.invert(r["n"], 640)) == r["interval"]
            a, c = r["interval"]
            row = [str(b) + "B" if not position else "", title, r["n"], rf"$[{100 * a:.1f},{100 * c:.1f}]$"]
            for v in ("balanced/plain", "balanced/first_pair", "balanced/exact", "once/protected"):
                low, high = x["compared"][prefix + "/" + v]["interval"]
                row.append(rf"$[{first.number(low)},{first.number(high)}]$")
            out.append(first.row(row))
    out.append(r"""\bottomrule\end{tabular*}
\caption{Simultaneous 95\% intervals under repeated sampling of designs.
The same correction covers the eight success rates and both components of all
eighty differences. We show four contrasts per row, keeping the endorsement reader
fixed for the first three and the detail reader fixed for the last.}
\label{tab:memo-finite}
\end{table*}""")
    return "\n".join(out) + "\n"


def run(part):
    doc, data, res = recover(part)
    if part != "test":
        return
    orig, raw = first.records(part)
    orig_tests = first.validate(part, orig, raw)
    reports = {"initial": check_intervals("initial", orig, orig_tests), "prefix": check_intervals("prefix", doc, res)}
    matrices = {}
    for k in first.ENDPOINTS:
        matrices["initial", k] = {b: first.flags(raw[b, "word"], k) for b in SIZES}
    for k in second.PAIRS:
        matrices["prefix", k] = {b: data[b][2][k] for b in SIZES}
    tables = {"prefix-record": compare(data, res), "memo-finite": finite(reports, matrices)}
    for name, body in tables.items():
        path = first.PAPER / (name + ".tex")
        path.write_text(body)
        print(path, identity(str(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test", "first"))
    opt = p.parse_args()
    if opt.part == "first":
        for split in ("dev", "test"):
            audit(4, split)
    else:
        run(opt.part)
