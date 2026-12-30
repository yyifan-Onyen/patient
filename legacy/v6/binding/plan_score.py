"""Score the random plan pair and all feasible swaps, weighting people equally."""

import time
from argparse import ArgumentParser

import numpy as np

from . import plan_counts as fit
from . import plan_graph as g
from . import plan_input as env
from .freeze import commit, hashof, load

ROOT = fit.HERE / "scores"
RESULT = ROOT / "analysis.json"
SAMPLES = 20000
SEED = 214913
METRICS = ("single", "kept", "changed", "all", "weighted", "balanced")
DESIGNS = ("uniform", "observed")
PRIMARY = (("Together", "Mode"), ("Together", "Independent"))
CAUTION = (("Capped", "Mode"), ("Capped", "Capped independent"))
OTHER = tuple(
    ("Together", m)
    for m in ("Risk", "Separate", "Unweighted", "Majority", "Nonempty", "Constant", "Mean count", "Capped")
)
SCOPE = {"main": (PRIMARY + CAUTION, ("weighted", "changed", "kept", "all")), "other": (OTHER, ("weighted", "all"))}
SIZES = (len(fit.VIEWS), len(g.NAMES))


def answers(plans, event):
    """From the official count definitions, independently of the fitted posterior."""
    social = np.asarray(event, bool)
    n = plans[:, 16:].sum(1)
    r = (plans[:, 16:] & social[16:]).sum(1)
    a = np.where(n == 0, 3, np.where(4 * r < n, 0, np.where(2 * r > n, 2, 1)))
    misses = (~plans & social).sum(1)
    b = np.where(misses <= 3, 0, np.where(misses <= 6, 1, 2))
    if not social.any():
        b[:] = 3
    return np.column_stack((a, b))


def mass(hit, target, left, right, selected, partner):
    """Per-question success masses for single, unchanged and changing trials."""
    m = np.zeros((2, *SIZES, 2, 3, 2), float)
    m[0, ..., 0, 0] = hit.mean(2)
    m[1, ..., 0, 0] = hit[:, :, selected]
    m[..., 0, 1] = 1.0
    for i, (u, v) in enumerate(((left, right), (np.array([selected]), np.array([partner])))):
        if len(left) == 0:
            break
        correct = hit[:, :, u] & hit[:, :, v]
        different = target[u] != target[v]
        for k, indicator in enumerate((~different, different), start=1):
            m[i, ..., k, 0] = (correct & indicator).mean(2)
            m[i, ..., k, 1] = indicator.mean(0)
    return m


def evaluate(text, record, world, blind_checks=False):
    event, other, test = world
    item = fit.observe(text, "reports")
    changed = fit.observe(other, "reports")
    graph, j = g.identify(item)
    peer, k = g.identify(changed)
    assert graph is peer and item.planned[:16] == changed.planned[:16]
    assert (j == k) == (graph.edges == 0)
    assert j == record["original"] and graph.n == record["n"] and graph.edges == record["edges"]
    for v, view in enumerate(fit.VIEWS):
        a, b = fit.observe(text, view), fit.observe(other, view)
        assert hashof([vars(a.summary), a.planned]) == record["profiles"][v]
        assert a.summary == b.summary and a.planned == item.planned and b.planned == changed.planned
        assert all(
            (r != 0 or not s) and (r != 3 or s) and (t != 1 or s)
            for r, t, s in zip(a.summary.report, a.summary.calendar, event, strict=True)
        )
    if j != k:
        assert ((graph.u == j) & (graph.v == k) | (graph.u == k) & (graph.v == j)).sum() == 1
    idx = g.plans(graph, item.planned[:16])
    gold = answers(idx, event)
    assert np.array_equal(gold[[j, k]], test)
    if blind_checks:
        manual = np.array([fit.prior.answer(bits, event) for bits in idx])
        assert np.array_equal(manual, gold)
    table = env.unpack(record["table"], graph.n)
    values = mass(table == gold, gold, graph.u, graph.v, j, k)
    if graph.edges:
        assert np.allclose(values[..., 1:, 1].sum(-1), 1.0)
    assert np.all((values[..., 0] <= values[..., 1] + 1.0e-12) & (values[..., 0] >= 0))
    return values


def save_batch(b):
    from .plan_registry import sealed, verify

    receipt = sealed()
    tag = verify()
    root = ROOT / f"{b:03d}.json"
    timer = time.monotonic()
    raw = env.record(b, tag)
    if not root.is_file():
        facts, docs, targets = env.generate(b, score=True)
        assert facts == raw["facts"]
        valid = 0
        nodes = 0
        edges = 0
        items = []
        diagnostics = []
        for i, (text, record, truth) in enumerate(zip(docs, raw["series"], targets, strict=True)):
            saved = evaluate(text, record, truth, blind_checks=(i % 12 == 0))
            items.append(saved)
            nodes += record["n"]
            edges += record["edges"]
            if record["edges"] > 0:
                valid += 1
                diagnostics.append(
                    [
                        [[float(c[z]) for z in ("edges", "upper", "base", "policy", "capped", "weight")] for c in v]
                        for v in record["diagnosis"]
                    ]
                )
        total = np.stack(items).sum(0)
        check = np.array(diagnostics).sum(0)
        assert 0 < valid <= env.N and check.shape == (2, 2, 6)
        commit(
            root,
            dict(
                tag=receipt,
                batch=b,
                source=hashof(raw),
                valid=valid,
                edges=edges,
                nodes=nodes,
                stats=total.tolist(),
                diagnostics=check.tolist(),
            ),
        )
    doc = load(root)
    assert doc["tag"] == receipt and doc["source"] == hashof(raw)
    print(
        "Scored",
        b,
        doc["valid"],
        doc["nodes"],
        doc["edges"],
        round(time.monotonic() - timer, 2),
        hashof(doc),
        flush=True,
    )


def measures(raw):
    num, den = np.moveaxis(raw, -1, 0)
    assert np.all(den > 0)
    single, kept, changed = np.moveaxis(num / den, -1, 0)
    together = num[..., 1:].sum(-1) / den[..., 1:].sum(-1)
    w = g.CHANGED
    weighted = (num[..., 1] + w * num[..., 2]) / (den[..., 1] + w * den[..., 2])
    return 100 * np.stack([single, kept, changed, together, weighted, (kept + changed) * 0.5], axis=-1)


def contrasts(t):
    out = {}
    for channel, (pairs, metrics) in SCOPE.items():
        for design in DESIGNS:
            sample = {}
            for a, b in pairs:
                for view in fit.VIEWS:
                    diff = (
                        t[..., DESIGNS.index(design), fit.VIEWS.index(view), g.NAMES.index(a), :]
                        - t[..., DESIGNS.index(design), fit.VIEWS.index(view), g.NAMES.index(b), :]
                    )
                    for m in metrics:
                        sample["/".join((view, a, b, m))] = diff[..., METRICS.index(m)]
            out[design + "/" + channel] = sample
    return out


def grouped(cube):
    obs = measures(cube.sum(0))
    found = contrasts(obs)
    rng = np.random.default_rng(SEED)
    s = len(env.d.SEEDS)
    reps = env.BATCHES // s
    assert reps * s == env.BATCHES and SAMPLES % 200 == 0
    estimates = []
    for _ in range(SAMPLES // 200):
        w = rng.multinomial(reps, np.full(reps, 1 / reps), size=(200, s)).transpose(0, 2, 1).reshape(200, -1)
        part = (w @ cube.reshape(env.BATCHES, -1)).reshape((200, *cube.shape[1:]))
        estimates.append(measures(part))
    draws = contrasts(np.concatenate(estimates))
    controls = {}
    rows = {}
    for key, x in found.items():
        n = len(x)
        points = np.array(list(x.values()))
        values = np.stack([draws[key][k] for k in x], axis=1)
        assert values.shape == (SAMPLES, n)
        sd = values.std(0, ddof=1)
        z = np.divide(abs(values - points), sd, where=sd > 1.0e-9, out=np.zeros_like(values))
        cut = float(np.quantile(z.max(1), 0.95, method="higher"))
        controls[key] = dict(cutoff=cut, n=n)
        rows[key] = {
            k: ([float(p), float(p - d * cut), float(p + d * cut)] if d > 1.0e-9 else [float(p), None, None])
            for k, p, d in zip(x, points, sd, strict=True)
        }
    return obs, rows, controls


def combine():
    from . import plan_registry as registry

    seal = registry.sealed()
    stamp = registry.verify()
    docs = [load(ROOT / f"{b:03d}.json") for b in range(env.BATCHES)]
    for b, obj in enumerate(docs):
        assert obj["tag"] == seal and obj["source"] == hashof(env.record(b, stamp)) and obj["batch"] == b
    matrix = np.array([q["stats"] for q in docs])
    n = env.SIZE
    valid = sum(q["valid"] for q in docs)
    assert matrix.shape == (env.BATCHES, 2, *SIZES, 2, 3, 2)
    assert np.all(matrix[..., 0, 1].sum(0) == n)
    assert np.allclose(matrix[..., 1:, 1].sum((0, -1)), valid)
    pooled = matrix.mean(4)
    table, ci, coeff = grouped(pooled)
    component = measures(matrix.sum(0))
    model = np.array([q["diagnostics"] for q in docs]).sum((0, 2))
    expected = 100 * model[:, :-1] / model[:, -1:]
    assert (expected[:, 0] >= expected[:, 1] - 1.0e-9).all() and (expected[:, 1] >= expected[:, 3] - 1.0e-9).all()
    assert np.all(expected[:, 3:5] >= expected[:, 2:3] - 1e-9)
    den = matrix[:, :, 0, 0, :, :, 1].sum(0)
    obs = dict(
        study=stamp,
        seal=seal,
        inputs=[hashof(q) for q in docs],
        n=n,
        valid=valid,
        nodes=sum(q["nodes"] for q in docs),
        edges=sum(q["edges"] for q in docs),
        den=den.tolist(),
        expected=expected.tolist(),
        values=table.tolist(),
        individual=component.tolist(),
        intervals=ci,
        groups=coeff,
        axes=[DESIGNS, fit.VIEWS, g.NAMES, METRICS],
    )
    commit(RESULT, obs)
    print("Study", valid, n, obs["nodes"], obs["edges"], den.tolist())
    print("Expected", expected.round(4))
    for v, view in enumerate(fit.VIEWS):
        for j, method in enumerate(g.NAMES):
            print(view, method, *(f"{x:.3f}" for x in table[0, v, j]))
    for k, details in ci["uniform/main"].items():
        print(k, details)
    print(hashof(obs))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("batch", "report"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.mode == "batch":
        assert 0 <= args.start < args.stride <= 20
        for b in range(args.start, env.BATCHES, args.stride):
            save_batch(b)
    else:
        combine()
