"""Small-instance certificates and a development-only check before locking."""

from argparse import ArgumentParser
from itertools import product

import numpy as np

from . import plan_check as pilot
from . import plan_counts as f
from . import plan_dual as dual
from . import plan_graph as g
from . import plan_input as env
from . import plan_registry as old
from . import plan_replay as independent
from . import plan_score as check


def tiny():
    random = np.random.default_rng(303663)
    sizes = [(0, 1, 0, 0), (0, 1, 0, 1), (1, 0, 0, 0), (0, 0, 4, 0), (0, 0, 1, 0), (0, 1, 5, 1)]
    cases = success = passes = 0
    gains = 0.0
    for day in [1, 3, 5, 6]:
        week = tuple((j + day) % 7 >= 5 for j in range(14))
        for shape in sizes:
            x = g.topology(week, shape)
            order = dual.incidence(x)
            assert np.array_equal(np.sort(order.ravel()), np.arange(x.edges * 2))
            for j in range(5):
                pay = random.normal(1.0, 2.0, (x.edges, 4, 4))
                if j == 1:
                    pay = pay.round(1)
                if j == 2:
                    pay.fill(0.2)
                orig = random.integers(0, 4, x.n)
                for it in [1, 3, 16]:
                    out, info = dual.improve(x, pay, order, orig, True, it)
                    act = np.array(list(product(range(4), repeat=x.n)))
                    exact = pay[np.arange(x.edges), act[:, x.u], act[:, x.v]].mean(1).max()
                    assert g.value(x, pay, out) >= g.value(x, pay, orig) - 1e-10
                    assert abs(info[3] - g.value(x, pay, out)) < 1e-10
                    assert info[2] >= exact - 1e-10 and info[3] <= exact + 1e-10
                    cases += 1
                    success += int(abs(exact - info[3]) < 1.0e-9)
                    passes += int(info[2] - info[3] < 1e-9)
                    gains += info[0] - info[2]
                labels = random.integers(0, 4, x.n)
                moved = pay.copy()
                cp = np.concatenate([moved.max(2), moved.max(1)])
                h = cp[order].mean(1)
                moved += 0.5 * ((h[x.u] - cp[: x.edges])[:, :, None] + (h[x.v] - cp[x.edges :])[:, None, :])
                before = pay[np.arange(x.edges), act[:, x.u], act[:, x.v]].sum(1)
                after = moved[np.arange(x.edges), act[:, x.u], act[:, x.v]].sum(1)
                assert (
                    np.max(abs(before - after)) < 1e-10
                    and abs(g.value(x, moved, labels) - g.value(x, pay, labels)) < 1.0e-10
                )
    print("Bounds checked", cases, "attained", success, "certified", passes, "mean reduction", round(gains / cases, 6))


def development():
    old.verify()
    old.sealed()
    for v in f.VIEWS:
        observations = []
        stats = []
        for s in env.d.SEEDS:
            params = old.model(s)[v]
            for j, (story, ref, days, _slot) in enumerate(pilot.development(s)):
                t, u = [f.observe(k, v) for k in story]
                graph, x = g.identify(t)
                pred, diagnostic = dual.infer(t.summary, t.planned[:16], graph, params, check=(j % 8 == 0))
                if j % 8 == 0:
                    answers, _ = g.infer(t.summary, t.planned[:16], graph, params)
                    for left, right in [
                        ("Mode", "Mode"),
                        ("Capped", "Local cap"),
                        ("Together", "Joint six"),
                        ("Risk", "Weighted endpoint"),
                    ]:
                        assert np.array_equal(answers[left], pred[dual.NAMES.index(right)])
                    other, _ = dual.infer(u.summary, u.planned[:16], g.identify(u)[0], params, check=False)
                    assert np.array_equal(other, pred)
                if graph.edges == 0:
                    continue
                gold, a, b, idx, peer = independent.truth(t, u, days, ref)
                assert idx == x and peer != x
                assert np.array_equal(gold, check.answers(g.plans(graph, t.planned[:16]), days))
                hits = pred == gold
                both = hits[:, a] & hits[:, b]
                agree = gold[a] == gold[b]

                def measure(flag, both=both, pred=pred):
                    return np.stack([(both & flag).mean((1, 2)), np.full(len(pred), flag.mean())], axis=1)

                observations.append(np.stack([measure(agree), measure(~agree)], axis=1))
                stats.extend(diagnostic)
        cube = np.stack(observations).sum(0)
        wins, n = cube[:, :, 0], cube[:, :, 1]
        w = np.array([[1.0, 6.0], [1.0, 1.0], [1.0, dual.PRICE]]).T
        z = np.concatenate([wins / n, wins @ w / (n @ w)], axis=1) * 100
        print(v, "stable changed six raw price")
        for y, q in zip(dual.NAMES, z, strict=True):
            print(y, q.round(3).tolist(), (q - z[0]).round(3).tolist())
        al = np.mean(stats, axis=0)
        print(
            len(stats),
            "predicted",
            np.round(al[:, :6] / al[:, 6, None] * 100, 4).tolist(),
            "steps/closed",
            al[:, 7:].round(4).tolist(),
        )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("test", "dev"))
    opt = p.parse_args()
    if opt.action == "test":
        tiny()
    else:
        development()
