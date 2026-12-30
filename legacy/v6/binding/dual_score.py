"""Compare a priced policy to mode, local budget and matched controls."""

import time
import zlib
from argparse import ArgumentParser
from base64 import b64decode

import numpy as np

from . import dual_data as data
from . import plan_counts as fit
from . import plan_dual as policy
from . import plan_graph as graph
from . import plan_replay as replay
from . import plan_score as scoring
from .freeze import commit, hashof, load

ROOT = data.ROOT / "results"
FINAL = ROOT / "report.json"
J = len(policy.NAMES)
KEYS = (*scoring.METRICS, "priced")
DRAWS = 20000
SEED = 31_826
# The same family spans both designs and both record views.
SCOPE = {
    "main": [("Price", "Mode", key) for key in ("weighted", "changed", "kept", "all")]
    + [("Price", "Local cap", "weighted")],
    "coupling": [
        ("Price", k, m) for k in ("Marginal", "Product", "Quantile", "Greedy") for m in ("weighted", "priced")
    ],
    "trade": [("Bounded six", k, "weighted") for k in ("Joint six", "Weighted endpoint", "Mode")]
    + [("Bounded six", "Mode", "kept")]
    + [("Raw", "Mode", k) for k in ("all", "kept", "changed")],
}


def evaluate(doc, record, ref):
    events, peer, labels = ref
    a, b = [fit.observe(d, "reports") for d in (doc, peer)]
    gold, u, v, x, y = replay.truth(a, b, events, labels)
    n, m = len(gold), len(u)
    assert record["signature"] == [n, m, x]
    for i, view in enumerate(fit.VIEWS):
        one, two = [fit.observe(d, view) for d in (doc, peer)]
        assert hashof([vars(one.summary), one.planned]) == record["profiles"][i]
        assert one.summary == two.summary and one.planned == a.planned and two.planned == b.planned
        assert all(
            (c != 1 or s) and (r != 3 or s) and (r != 0 or not s)
            for c, r, s in zip(one.summary.calendar, one.summary.report, events, strict=True)
        )
    g, j = graph.identify(a)
    assert j == x and graph.identify(b)[1] == y
    np.testing.assert_array_equal(gold, scoring.answers(graph.plans(g, a.planned[:16]), events))
    # Topology comparison is insensitive to ordering and direction.
    edge_keys = np.minimum(g.u, g.v) * g.n + np.maximum(g.u, g.v)
    assert np.array_equal(np.sort(edge_keys), u * n + v)
    pred = np.frombuffer(zlib.decompress(b64decode(record["forecast"], validate=True)), np.uint8).reshape(2, J, n, 2)
    assert pred.max() < 4
    success = pred == gold
    results = np.zeros((2, 2, J, 2, 3, 2))
    for design, (left, right) in enumerate([(u, v), (np.array([x]), np.array([y]))]):
        results[design, ..., 0, 0] = success.mean(2) if design == 0 else success[:, :, x]
        results[design, ..., 0, 1] = 1.0
        if m == 0:
            continue
        both = success[:, :, left] & success[:, :, right]
        same = gold[left] == gold[right]
        for k, sel in enumerate([same, ~same], 1):
            results[design, ..., k, 0] = (both & sel).mean(2)
            results[design, ..., k, 1] = sel.mean(0)
        assert np.allclose(results[design, ..., 1:, 1].sum(-1), 1.0)
    assert (results[..., 0] <= results[..., 1] + 1.0e-12).all()
    audit = None
    if m:
        audit = np.asarray(record["log"])
        assert audit.shape == (2, 2, 3, len(policy.LOG))
        assert (audit[..., 0] + 1.0e-10 >= audit[..., 1]).all()
        assert (audit[..., 1] + 1.0e-10 >= audit[..., 2]).all()
        assert (audit[..., 2] + 1.0e-10 >= audit[..., 5]).all()
        assert (audit[..., 5] + 1.0e-10 >= audit[..., 4]).all()
        assert (audit[..., 4] + 1.0e-10 >= audit[..., 3]).all()
        assert np.array_equal(audit[..., 2] - audit[..., 5] <= 1.0e-9, audit[..., 8])
    return results, audit


def result_file(b):
    return ROOT / f"{b:03d}.json"


def assess(b):
    from . import dual_lock

    tic = time.monotonic()
    seal = dual_lock.sealed()
    record = data.read(b, dual_lock.verify())
    if not result_file(b).is_file():
        info, stories, labels = data.generate(b, score=True)
        assert record["info"] == info
        values = []
        diagnostics = []
        size = []
        for text, r, f in zip(stories, record["individual"], labels, strict=True):
            a, c = evaluate(text, r, f)
            values.append(a)
            size.append(r["signature"][:2])
            if c is not None:
                diagnostics.append(c)
        assert len(values) == data.N
        n, m = np.sum(size, axis=0)
        doc = dict(
            seal=seal,
            parent=hashof(record),
            batch=b,
            n=int(n),
            m=int(m),
            valid=len(diagnostics),
            total=np.sum(values, axis=0).tolist(),
            audit=np.sum(diagnostics, axis=0).tolist(),
        )
        commit(result_file(b), doc)
    obj = load(result_file(b))
    assert obj["seal"] == seal and obj["parent"] == hashof(record)
    print("Scored", b, hashof(obj), round(time.monotonic() - tic, 2), flush=True)


def measures(cube):
    p = np.array([0, 1, policy.PRICE])
    price = (cube[..., 0] @ p) / (cube[..., 1] @ p)
    scores = scoring.measures(cube)
    return np.concatenate([scores, (price * 100)[..., None]], axis=-1)


def differences(result):
    out = {}
    for category, group in SCOPE.items():
        table = {}
        for i, design in enumerate(scoring.DESIGNS):
            for k, view in enumerate(fit.VIEWS):
                for a, b, m in group:
                    j = KEYS.index(m)
                    diff = result[..., i, k, policy.NAMES.index(a), j] - result[..., i, k, policy.NAMES.index(b), j]
                    table["/".join((design, view, a, b, m))] = diff
        out[category] = table
    return out


def grouped(cube):
    assert cube.shape == (data.BATCHES, 2, 2, J, 3, 2)
    values = measures(cube.sum(0))
    pairs = differences(values)
    boot = []
    rng = np.random.default_rng(SEED)
    h = data.BATCHES // 4
    assert 4 * h == data.BATCHES and DRAWS % 200 == 0
    for _ in range(DRAWS // 200):
        w = rng.multinomial(h, np.full(h, 1 / h), size=(200, 4)).transpose(0, 2, 1).reshape(200, -1)
        assert (w.reshape(200, h, 4).sum(1) == h).all()
        replicas = (w @ cube.reshape(data.BATCHES, -1)).reshape((200, *cube.shape[1:]))
        boot.append(measures(replicas))
    samples = differences(np.concatenate(boot))
    intervals = {}
    controls = {}
    for group, t in pairs.items():
        cols = np.column_stack([samples[group][k] for k in t])
        obs = np.array(list(t.values()))
        spread = cols.std(0, ddof=1)
        assert cols.shape == (DRAWS, len(t))
        std = np.divide(abs(cols - obs), spread, out=np.zeros_like(cols), where=spread > 1e-9)
        critical = float(np.quantile(std.max(1), 0.95, method="higher"))
        controls[group] = dict(n=len(t), critical=critical)
        intervals[group] = {
            k: [float(p), float(p - critical * d), float(p + critical * d)] if d > 1.0e-9 else [float(p), None, None]
            for k, p, d in zip(t, obs, spread, strict=True)
        }
    return values, intervals, controls


def summarize():
    from . import dual_lock

    seal = dual_lock.sealed()
    plan = dual_lock.verify()
    rows = [load(result_file(b)) for b in range(data.BATCHES)]
    for b, z in enumerate(rows):
        assert z["batch"] == b and z["seal"] == seal and z["parent"] == hashof(data.read(b, plan))
    cube = np.array([r["total"] for r in rows])
    audit = np.array([r["audit"] for r in rows])
    n, m, valid = [sum(row[k] for row in rows) for k in ("n", "m", "valid")]
    assert cube.shape == (data.BATCHES, 2, 2, J, 2, 3, 2) and np.all(cube[..., 0, 1] == data.N)
    assert np.allclose(cube[..., 1:, 1].sum((0, -1)), valid)
    averages = cube.mean(4)
    values, intervals, groups = grouped(averages)
    estimates = audit.sum((0, 2)) / (2 * valid)
    normalized = 100 * estimates[..., :6] / estimates[..., 6, None]
    byfit = np.stack([measures(averages[i::4].sum(0)) for i in range(4)])
    result = dict(
        plan=plan,
        seal=seal,
        batches=[hashof(r) for r in rows],
        n=data.SIZE,
        valid=valid,
        nodes=n,
        edges=m,
        counts=cube[:, :, 0, 0, :, :, 1].sum(0).tolist(),
        axes=[scoring.DESIGNS, fit.VIEWS, policy.NAMES, KEYS],
        values=values.tolist(),
        questions=measures(cube.sum(0)).tolist(),
        groups=groups,
        intervals=intervals,
        conditional=byfit.tolist(),
        expected=normalized.tolist(),
        audit=estimates.tolist(),
    )
    commit(FINAL, result)
    print("People", data.SIZE, valid, "nodes", n, "edges", m)
    for j, k in enumerate(fit.VIEWS):
        print(k, "predicted", normalized[j].round(4).tolist(), estimates[j, :, 7:].round(5).tolist())
        for i, v in enumerate(policy.NAMES):
            print(v, *(f"{r:.3f}" for r in values[0, j, i]))
    for k, t in intervals["main"].items():
        print(k, *(round(a, 4) if a is not None else None for a in t))
    print(hashof(result))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("batch", "report"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.action == "report":
        summarize()
    else:
        assert 0 <= args.start < args.stride <= 24
        for b in range(args.start, data.BATCHES, args.stride):
            assess(b)
