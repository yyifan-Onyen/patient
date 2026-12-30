"""Join registered fixed-input measurements to the independent optimizer audit.

This file reads only development panels and training histories. No hypothesis
tests are conducted. The multiple checkpoints and repeated histories are not
treated as independent samples.
"""

import csv
import math
from argparse import ArgumentParser
from collections import Counter
from statistics import fmean

import numpy as np

from . import agreement_dense as runtime
from . import agreement_panel as panel
from . import moment_display
from . import no_signal as rec
from .assessment import identity
from .freeze import commit, hashof, load

TRUTH = ("both", "true", "false")
PART = ("initial", "zero", "active")
MEASURES = (
    "signed",
    "absolute",
    "yes_before",
    "yes_after",
    "no_after",
    "positive",
    "winner_change",
    "best_after",
    "alt_yes_after",
    "alt_no_after",
    "greater",
    "margin_before",
    "margin_after",
)


def inputs():
    a = panel.verify()
    assert a == runtime.STUDY
    assert rec.verify() == load(panel.LOG)["parent"]
    layout = []
    for b in rec.MODELS:
        z = load(panel.ROOT / f"layout-{b}.json")
        assert z["inputs"] == a and z["b"] == b
        assert z["implementation"] == identity("binding/agreement_dense.py")
        assert z["logits"] == [2430976, 2430976]
        layout.append(z)
    flags = dict(registration=a, strides=layout[0]["implementation"], compare=hashof(layout))
    assert flags == load(runtime.SUB)
    rows = rec.cases("dev")
    assert len(rows) == 960 and Counter(map(lambda r: r["match"], rows)) == {True: 480, False: 480}
    assert len(set(x["source"] for x in rows)) == 60
    mask = np.asarray([bool(x["match"]) for x in rows])
    return hashof(flags), mask, layout


def read(b, m, t, stamp, layout):
    z = load(panel.location(b, m, t))
    assert (z["model"], z["size"], z["step"]) == (m, b, t)
    assert z["plan"] == runtime.STUDY and z["execution"] == stamp
    rows = z["rows"]
    score, p = [np.asarray([r[k] for r in rows], dtype=np.float64) for k in ("scores", "p")]
    assert score.shape == p.shape == (960, 6)
    assert np.all(np.isfinite(score)) and np.all(p >= 0) and np.all(p.sum(1) < 1.000002)
    # Check the six recorded scores share a normalizer, allowing float32
    # softmax underflow for tokens with nearly zero probability.
    main = p > 1.0e-35
    denoms = np.log(np.maximum(p, 1.0e-35)) - score
    diff = denoms[:, 0, None] - denoms
    assert np.all(main[:, 0]) and abs(diff[main]).max() < 1.0e-4
    best = np.array([r["best"] for r in rows])
    assert best.shape == (960,) and best.min() >= 0 and best.max() < 151936
    assert (best[p[:, 0] > 0.500001] == 9454).all()
    assert (best[p[:, 1] > 0.500001] == 2753).all()
    batch = None
    if not t:
        batch = 0
    elif m == panel.policy_list(b)[0] and t == 32:
        batch = -1
    repeat = None
    if batch is not None:
        assert layout["b"] == b
        ids = panel.panel(b)[0][batch][0]
        repeat = hashof([rows[k] for k in sorted(ids)]) == layout["values"][m]
    return (score[:, 0] - score[:, 1], p, best), dict(
        size=b,
        run=m,
        step=t,
        hash=hashof(z),
        repeat=repeat,
        torch=z["torch"],
        transformers=z["transformers"],
        threads=z["threads"],
    )


def contrast(before, after, ix):
    a, p0, t0 = before
    b, p1, t1 = after
    vals = dict(
        signed=b - a,
        absolute=np.abs(b - a),
        yes_before=p0[:, 0],
        yes_after=p1[:, 0],
        no_after=p1[:, 1],
        positive=b > 0,
        winner_change=t0 != t1,
        best_after=t1 == 9454,
        alt_yes_after=p1[:, ::2].sum(1),
        alt_no_after=p1[:, 1::2].sum(1),
        greater=b > a,
        margin_before=a,
        margin_after=b,
    )
    ans = {k: float(v[ix].mean()) for k, v in vals.items()}
    assert tuple(ans) == MEASURES
    assert ans["absolute"] + 1.0e-12 >= abs(ans["signed"])
    assert math.isclose(ans["margin_after"] - ans["margin_before"], ans["signed"], abs_tol=2.0e-13)
    return ans


def pieces(b, stamp, truth, layout):
    evidence = {}
    checkpoints = []
    for m, t in panel.plan(b):
        v, z = read(b, m, t, stamp, layout)
        checkpoints.append(z)
        evidence[m, t] = v
    assert len(evidence) == 31
    rows = []
    # The 4B group has no active intervals. Preserve the explicit zero in the audit.
    counts = Counter(dict.fromkeys(PART, 0))
    intervals = [x for x in moment_display.entries() if x["run"] in panel.policy_list(b)]
    assert len(intervals) == 21
    elements = [(m, 0, 32, None) for m in panel.policy_list(b)] + [
        (i["run"], i["begin"], i["end"], i) for i in intervals
    ]
    for name, u, v, x in elements:
        phase = "initial" if u == 0 else "active" if x["training"]["active"] else "zero"
        counts[phase] += 1
        prev = evidence[(name, u) if u else ("frozen", 0)]
        curr = evidence[name, v]
        masks = (np.ones_like(truth), truth, ~truth)
        k = [contrast(prev, curr, ix) for ix in masks]
        for key in MEASURES:
            assert abs(k[0][key] - (k[1][key] + k[2][key]) / 2) < 1e-12
        for sel, data in zip(TRUTH, k, strict=True):
            rows.append(
                dict(
                    size=b,
                    run=name,
                    start=u,
                    end=v,
                    phase=phase,
                    truth=sel,
                    movement=x["scaled"]["relative"] if x else None,
                    **data,
                )
            )
    assert counts == {"initial": 9, "zero": 21 if b == 4 else 15, "active": 0 if b == 4 else 6}
    return rows, checkpoints


def means(rows, sizes):
    for b in sizes:
        for arm in PART:
            for sel in TRUTH:
                s = [r for r in rows if r["size"] == b and r["phase"] == arm and r["truth"] == sel]
                if s:
                    yield dict(
                        size=b, phase=arm, truth=sel, count=len(s), **{k: fmean(r[k] for r in s) for k in MEASURES}
                    )


def tabulate(table):
    def row(v):
        return " & ".join(map(str, v)) + r" \\"

    lines = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{llrrrr}\toprule",
        row(["Size", "Steps", "$N$", r"$\Delta d$", r"$|\Delta d|$", r"$p_Y$"]),
        r"\midrule",
    ]
    for r in table:
        if r["truth"] != "both":
            continue
        if r["size"] == 8 and r["phase"] == "initial":
            lines.append(r"\midrule")
        lines.append(
            row(
                [
                    str(r["size"]) + "B",
                    {"zero": "Zero", "active": "Mixed", "initial": "1--32"}[r["phase"]],
                    r["count"],
                    f"{r['signed']:+.3f}",
                    f"{r['absolute']:.3f}",
                    f"{100 * r['yes_after']:.3f}",
                ]
            )
        )
    lines.extend(
        [
            r"\bottomrule\end{tabular}",
            r"""\caption{Initial token on identical development prompts.
The first row for each size compares the frozen model with step 32.
Later intervals have no new gradients (Zero) or some new gradients (Mixed).
We report the mean signed and mean absolute change in the logit difference
$d$ between \texttt{Yes} and \texttt{No}, and the final probability of
\texttt{Yes} in percent. Each of $N$ intervals contributes equally.}
\label{tab:first-token}\end{table}""",
        ]
    )
    return "\n".join(lines) + "\n"


def run(sizes, publish=False):
    stamp, truth, layout = inputs()
    observations = []
    files = []
    for b in sizes:
        r, m = pieces(b, stamp, truth, next(a for a in layout if a["b"] == b))
        observations.extend(r)
        files.extend(m)
    assert len({(x["size"], x["run"], x["step"]) for x in files}) == len(sizes) * 31
    assert len({(x["torch"], x["transformers"]) for x in files}) == 1
    print(
        "Repeated first and last batches",
        [(x["size"], x["run"], x["repeat"]) for x in files if x["repeat"] is not None],
    )
    table = list(means(observations, sizes))
    for r in table:
        print(
            *(r[k] for k in ["size", "phase", "truth", "count"]),
            *(
                key + "=" + format(r[key], ".7g")
                for key in ("signed", "absolute", "yes_before", "yes_after", "best_after", "winner_change")
            ),
        )
    if publish:
        assert tuple(sizes) == rec.MODELS
        result = dict(execution=stamp, files=files, rows=observations, summary=table)
        out = panel.ROOT / "report"
        commit(out / "results.json", result)
        for name, s in [("intervals", observations), ("averages", table), ("snapshots", files)]:
            with (out / (name + ".csv")).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, list(s[0]))
                writer.writeheader()
                writer.writerows(s)
        (moment_display.PAPER / "agreement-table.tex").write_text(tabulate(table))
        print("Export", hashof(result))


def test():
    # Two equally weighted groups, one margin increases by two logits and
    # the other decreases by two. The signed mean masks both changes.
    z = np.zeros((4, 6))
    z[:, 0] = 0.5
    z[:, 1] = 0.2
    u = np.array([1.0, 2.0, 3.0, 4.0])
    v = np.array([2, 2, -2, -2])
    t = np.array([9454, 9454, 9454, 9454])
    t2 = t.copy()
    t2[0] = 2753
    stat = contrast((u, z, t), (u + v, z, t2), np.ones_like(t, dtype=bool))
    assert stat["signed"] == 0 and stat["absolute"] == 2.0 and stat["winner_change"] == 0.25
    stamp, truth, layout = inputs()
    assert len(stamp) == 64 and len(layout) == 2 and truth.sum() == 480
    print("Verified registry", stamp)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("command", choices=["test", "report", "publish"])
    p.add_argument("--sizes", type=int, nargs="+", choices=rec.MODELS, default=list(rec.MODELS))
    a = p.parse_args()
    if a.command == "test":
        test()
    else:
        run(a.sizes, a.command == "publish")
