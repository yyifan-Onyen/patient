"""Check the hidden-name decision study on small exact problems and development only."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import approx_fprime

from . import plan_counts as fit
from . import plan_graph as graph
from . import title_swap as env


def exact():
    rng = np.random.default_rng(876)
    week = tuple(j % 7 > 4 for j in range(30))
    # Each possible arrangement under one choice of date classes.
    counts = 0
    for ns in product(range(6), range(3), range(6), range(3)):
        g = graph.topology(week[-14:], ns)
        assert len(g.index) == g.n
        assert np.all(np.sum(g.suffix[g.u] != g.suffix[g.v], axis=-1) == 2)
        counts += g.n
    assert counts == 2**14
    print("All 324 spaces, plans", counts)
    for trial in range(52):
        num = trial % 7
        series = rng.choice(np.arange(30), num, replace=False)
        prob = np.zeros(30)
        prob[series] = rng.random(num)
        if trial % 3 == 0:
            prob[series[:1]] = 1.0
        assumptions = tuple(rng.random(30) < 0.58)
        s = fit.Summary(tuple(map(int, prob > 0)), week, (-1,) * 30)
        d = fit.Diary(s, assumptions)
        if trial == 0:
            d = replace(d, planned=(True,) * 30)
        if trial == 1:
            d = replace(d, planned=(False,) * 30)
        g, k = graph.identify(d)
        start = d.planned[:16]
        plans = graph.plans(g, start)
        assert tuple(plans[k]) == d.planned
        check_nodes = np.unique(np.r_[k, rng.integers(g.n, size=6)])
        check_edges = np.unique(rng.integers(g.edges, size=8)) if g.edges else np.array([], int)
        labels = np.unique(np.r_[check_nodes, g.u[check_edges], g.v[check_edges]])
        mass = np.zeros((2, g.n, 4))
        joint = np.zeros((2, g.edges, 4, 4))
        combo = np.zeros((g.n, 4, 4))
        bits = np.zeros(30, bool)
        for pattern in product((False, True), repeat=num):
            bits[series] = pattern
            w = float(np.prod(np.where(bits, prob, 1.0 - prob)))
            memo = {i: fit.prior.answer(plans[i], bits) for i in labels}
            for i, y in memo.items():
                combo[i, y[0], y[1]] += w
                for j in range(2):
                    mass[j, i, y[j]] += w
            for edge_id in check_edges:
                for j in range(2):
                    joint[j, edge_id, memo[g.u[edge_id]][j], memo[g.v[edge_id]][j]] += w
        for q in range(2):
            n, e = graph.beliefs(g, start, prob, q)
            np.testing.assert_allclose(n[labels], mass[q, labels], atol=1e-12)
            np.testing.assert_allclose(e[check_edges], joint[q, check_edges], atol=1e-12)
            results = graph.assign(g, graph.utility(e), n.argmax(1), True)
            assert len(results) == g.n
        pairs = np.array(list(product(range(4), repeat=2)))
        values, _ = fit.likelihood(np.tile(prob, (16, 1)), np.tile(plans[k], (16, 1)), pairs)
        np.testing.assert_allclose(values.reshape(4, 4), combo[k], atol=1.0e-12)
    print("Checked 52 graphs against explicit joint day patterns, both targets and edge objectives.")


def grad():
    rng = np.random.default_rng(9178)
    worst = 0.0
    for _ in range(14):
        n, d = 21, 5
        x = rng.normal(size=(n, 30, d))
        present = rng.random((n, 30)) > 0.55
        planned = rng.random((n, 30)) > 0.6
        status = (rng.random((n, 30)) > 0.6) & present
        status[0] = False
        present = present.astype(int)
        present[status & (rng.random((n, 30)) < 0.35)] = 3
        y = np.array([fit.prior.answer(a, b) for a, b in zip(planned, status, strict=True)])
        init = rng.normal(0, 0.3, d)
        delta = approx_fprime(init, lambda t, data=(x, present, planned, y): fit.objective(t, *data)[0], epsilon=2.0e-7)
        loss, analytic = fit.objective(init, x, present, planned, y)
        assert loss >= 0
        worst = max(worst, np.max(abs(delta - analytic)))
    assert worst < 3.0e-5
    print("Maximum absolute difference in gradients", worst)


def development(seed):
    a = env.d.resources()
    cast, base = env.sim.profile_map(a, seed)
    roster = {p["id"]: p for p in cast}
    for j, k in enumerate(a.ids["dev"]):
        p = roster[k]
        events, original = env.old.one(p, base, base)
        new, pair, slot = env.change(original, 135140 + j)
        t = np.array([env.old.target(p, events, q) for q in (original, new)])[:, fit.prior.J]
        yield [x[0] for x in pair], t, [bool(day["social"]["activities"]) for day in events], slot


def dev():
    for view in fit.VIEWS:
        rows = []
        all_answers = []
        actual = []
        for seed in env.d.SEEDS:
            model = fit.fit(seed)
            for texts, y, activity, slot in development(seed):
                d, e = [fit.observe(t, view) for t in texts]
                g, k = graph.identify(d)
                peer, z = graph.identify(e)
                assert d.summary == e.summary and g is peer and d.planned[:16] == e.planned[:16]
                table, audit = graph.infer(d.summary, d.planned[:16], g, model[view], True)
                # Episodic labels are computed after scoring the graph.
                all_plans = graph.plans(g, d.planned[:16])
                links = np.r_[g.v[g.u == k], g.u[g.v == k]]
                assert len(links) == g.degree and ((slot is None) == (not len(links)))
                if slot is None:
                    continue
                assert z in links
                assert np.array_equal(y, [fit.prior.answer(d.planned, activity), fit.prior.answer(e.planned, activity)])
                detail = np.array([fit.prior.answer(all_plans[i], activity) for i in links])
                check = np.stack([table[m][[k, z]] for m in graph.NAMES])
                actual.append((y, check))
                out = np.stack([table[m][links] for m in graph.NAMES])
                start = check[:, 0]
                hits = (start[:, None, :] == y[0]) & (out == detail)
                change = detail != y[0]
                row = [
                    np.broadcast_to(change.mean(0), start.shape),
                    (hits & change).mean(1),
                    (hits & ~change).mean(1),
                    (start == y[0]).astype(float),
                    (hits * (1 + 5 * change)).mean(1),
                ]
                rows.append(row)
                all_answers.append(audit)
        a, b, c, t, w = np.array(rows).mean((0, 3))
        y = np.stack([v[0] for v in actual])
        p = np.stack([v[1] for v in actual])
        hit = (y[:, None] == p).all(2)
        move = (y[:, 0] != y[:, 1])[:, None]
        print(view, len(rows), len(all_answers), round(a[0], 3), int(move.sum()))
        for i, m in enumerate(graph.NAMES):
            print(
                m,
                *[
                    round(100 * u, 3)
                    for u in (t[i], b[i] / a[i], c[i] / (1 - a[i]), b[i] + c[i], w[i] / (1 + 5 * a[i]))
                ],
                (hit & move)[:, i].sum(),
                (hit & ~move)[:, i].sum(),
                flush=True,
            )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("task", choices=("test", "dev"))
    task = p.parse_args().task
    if task == "test":
        grad()
        exact()
    else:
        dev()
