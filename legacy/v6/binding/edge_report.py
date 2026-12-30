"""Quantify how much scope remains for redistributing particular corrections.

The two 4B summary results motivated this follow-up. All policies take
exactly the same inputs as the original spectral calculation. A per-edge
upper envelope depends on the evaluated labels and is for diagnosis only.
"""

import argparse

import numpy as np

from . import correction_graph as cg
from . import cycle_reader as cr
from . import edge_limit as rule
from . import freeze
from .assessment import identity
from .diagnostics import infer

ROOT = cr.ROOT / "limits"


def register():
    path = ROOT / "plan.json"
    if not path.exists():
        assert not any(cr.destination(8, a, s).exists() for a in cr.READERS for s in cr.PARTS)
        assert all(cr.destination(4, a, s).exists() for a in cr.READERS for s in cr.PARTS)
    plan = dict(
        elicitation=freeze.hashof(cr.register()),
        seen_before_design=["4B development", "4B original held-out projection outcomes"],
        choices=rule.METHODS,
        limit=rule.LIMIT,
        threshold=0.01,
        method="Largest feasible improvement in a single pair, one choice per public graph",
        uncertainty="bootstrap 10000 cards",
        code={k: identity(f"binding/{k}.py") for k in ("edge_limit", "edge_report", "diagnostics", "cycle_result")},
    )
    freeze.commit(path, plan)
    return freeze.hashof(plan)


def stats(x):
    y = infer(np.asarray(x).reshape(-1, 24).mean(1))
    return {k: float(y[k]) for k in ("delta", "lo", "hi")}


def report(b, part, arm, digest):
    reader = cr.label(b, arm)
    data = cr.destination(b, arm, part)
    parent = freeze.load(cr.ROOT / "report" / part / f"{reader}.json")
    assert parent["parent"] == identity(str(data))
    records = list(cr.families(part))
    assert len(records) * 6 == parent["n"]
    assert len({r.source for r in records}) * 4 == len(records)
    assert all(len({x.source for x in records[i : i + 4]}) == 1 for i in range(0, len(records), 4))
    scores = {k: [] for k in rule.METHODS}
    upper = []
    for r, logps in zip(records, freeze.load(data)["values"], strict=True):
        tables, limits = rule.all_edges(cg.probabilities(logps))
        # All operations above see the same scores even if the hidden
        # assignment changes. Only the evaluation uses r.target.
        for k, v in tables.items():
            scores[k].append(cg.outcomes(v, r.target))
        upper.extend(limits[r.target])
    bound = np.asarray(upper)
    arrays = {k: np.concatenate(v) for k, v in scores.items()}
    for k in ("read", "project"):
        old = parent["metrics"][k]
        assert abs(old["joint"] - arrays[k][:, 0].mean()) < 1.0e-10
        assert abs(old["corrected"] - arrays[k][:, 1:3].mean()) < 1.0e-10
    results = {}
    for k, y in arrays.items():
        x = arrays["read"]
        assert np.array_equal(y[:, 3:], x[:, 3:])
        d = y[:, 0] - x[:, 0]
        c = y[:, 1:3] - x[:, 1:3]
        assert d.min() >= -1.0e-8 and max(d - bound) < 1.0e-8
        results[k] = dict(
            joint=stats(d),
            correction=stats(c.mean(1)),
            change_gt_1pt=int((d > 0.01).sum()),
            loss_gt_1pt=int((c < -0.01 - 1.0e-10).sum()),
            worst=float(c.min()),
            best=float(c.max()),
            lost=int((c < -1.0e-8).sum()),
        )
        if k.endswith("bounded"):
            assert results[k]["loss_gt_1pt"] == 0
    record = dict(
        design=digest,
        name=reader,
        parent=parent["parent"],
        n=len(bound),
        limits=stats(bound),
        positive_gt_1pt=int((bound > 0.01).sum()),
        data=results,
    )
    freeze.commit(ROOT / part / f"{reader}.json", record)
    print(reader, part, round(np.mean(bound) * 100, 5), record["positive_gt_1pt"], flush=True)
    for k, r in results.items():
        print(
            k,
            f"{100 * r['joint']['delta']:.6f} {100 * r['correction']['delta']:.5f} "
            f"{r['loss_gt_1pt']} {100 * r['worst']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("register", *cr.PARTS))
    cli.add_argument("--sizes", type=int, choices=cr.SIZES, default=cr.SIZES, nargs="+")
    args = cli.parse_args()
    label = register()
    print("Limits", label)
    if args.stage != "register":
        for size in args.sizes:
            for version in cr.READERS:
                report(size, args.stage, version, label)
