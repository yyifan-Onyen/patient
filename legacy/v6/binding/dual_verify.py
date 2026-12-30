"""Direct re-count with edge weights, replay all paired bootstrap contrasts."""

import zlib
from argparse import ArgumentParser
from base64 import b64decode

import numpy as np

from . import dual_data as data
from . import dual_lock as lock
from . import dual_score as initial
from . import plan_counts as f
from . import plan_dual as alg
from . import plan_graph as g
from .assessment import identity
from .freeze import commit, hashof, load

PREVIOUS = "6883d1224ca9604845a2a3fcc4f046aea6ce9cccf0830b3213c87f29db1a765c"
OUT = data.ROOT / "recheck"


def one(text, answer, ref):
    event, peer, official = ref
    observed, adjacent = [f.observe(s, "calendar") for s in (text, peer)]
    net, x = g.identify(observed)
    same, y = g.identify(adjacent)
    assert observed.summary == adjacent.summary and same is net
    assert answer["signature"] == [net.n, net.edges, x]
    plan = np.asarray(net.suffix, dtype=int)
    flags = np.array(event, dtype=int)
    c = plan @ flags[16:]
    k = plan.sum(1)
    first = np.full(net.n, 1)
    first[np.less(4 * c, k)] = 0
    first[np.greater(2 * c, k)] = 2
    first[k == 0] = 3
    initial_days = int(np.dot(observed.planned[:16], flags[:16]))
    missed = flags.sum() - c - initial_days
    second = (missed > 3).astype(int) + (missed > 6).astype(int)
    if not flags.sum():
        second[:] = 3
    gold = np.array([first, second]).T
    np.testing.assert_equal(gold[[x, y]], official)
    payload = zlib.decompress(b64decode(answer["forecast"], validate=True))
    arr = np.frombuffer(payload, np.uint8).reshape(2, 11, net.n, 2)
    success = arr == gold
    output = np.zeros((2, 2, 11, 2, 3, 2))
    output[0, ..., 0, 0] = success.sum(2) / net.n
    output[1, ..., 0, 0] = success[:, :, x]
    output[..., 0, 1] = 1.0
    alternatives = (arr != arr[:, 1:2]).mean(2)
    if net.edges:
        a, b = net.u, net.v
        equal = np.equal(gold[a], gold[b])
        correct = success[:, :, a] & success[:, :, b]
        for r in (0, 1):
            z = correct if r == 0 else (success[:, :, x] & success[:, :, y])[:, :, None]
            flag = equal if r == 0 else (gold[x] == gold[y])[None, :]
            output[r, ..., 1, 0] = (z * flag).sum(2) / len(flag)
            output[r, ..., 1, 1] = flag.sum(0) / len(flag)
            output[r, ..., 2, 0] = z.mean(2) - output[r, ..., 1, 0]
            output[r, ..., 2, 1] = 1.0 - output[r, ..., 1, 1]
    return output, alternatives


def batch(b):
    current = data.read(b, lock.verify())
    checked = load(initial.result_file(b))
    assert checked["seal"] == lock.sealed() and checked["parent"] == hashof(current)
    dest = OUT / f"{b:03d}.json"
    if not dest.exists():
        info, reports, labels = data.generate(b, score=True)
        assert info == current["info"]
        sums = []
        agreements = []
        for doc, z, target in zip(reports, current["individual"], labels, strict=True):
            raw, change = one(doc, z, target)
            sums.append(raw)
            agreements.append(change)
        output = np.stack(sums)
        np.testing.assert_allclose(output.sum(0), checked["total"], rtol=0, atol=5.0e-12)
        commit(
            dest,
            dict(
                code=identity(__file__),
                batch=b,
                prior=hashof(checked),
                difference=np.mean(agreements, axis=0).tolist(),
                total=output.sum((0, 4)).tolist(),
            ),
        )
    assert load(dest)["prior"] == hashof(checked)
    print("Replayed", b, flush=True)


def rates(cube):
    x, y = cube[..., 0], cube[..., 1]

    def mixed(w):
        return (x[..., 1] + w * x[..., 2]) / (y[..., 1] + w * y[..., 2])

    return dict(
        single=x[..., 0] / y[..., 0],
        kept=x[..., 1] / y[..., 1],
        changed=x[..., 2] / y[..., 2],
        all=mixed(1),
        weighted=mixed(6),
        balanced=0.5 * (x[..., 1] / y[..., 1] + x[..., 2] / y[..., 2]),
        priced=mixed(2.25),
    )


def recompute():
    z = load(initial.FINAL)
    assert hashof(z) == PREVIOUS
    assert tuple(z["axes"][2]) == alg.NAMES
    rows = [load(OUT / f"{i:03d}.json") for i in range(data.BATCHES)]
    for i, obj in enumerate(rows):
        assert obj["prior"] == z["batches"][i] and obj["code"] == identity(__file__) and obj["batch"] == i
    cube = np.array([r["total"] for r in rows])
    n = data.BATCHES // 4
    strata = cube.reshape(n, 4, -1).swapaxes(0, 1)

    def fold(w):
        counts = np.sum([w[:, i] @ strata[i] for i in range(4)], axis=0)
        sums = counts.reshape((len(w), *cube.shape[1:]))
        out = rates(sums)
        return {k: 100 * x for k, x in out.items()}

    real = fold(np.ones((1, 4, n)))
    for k, i in enumerate(z["axes"][-1]):
        np.testing.assert_allclose(real[i][0], np.array(z["values"])[..., k], atol=1e-10, rtol=0)
    rng = np.random.default_rng(31826)
    stats = {k: [] for k in z["intervals"]}
    for _ in range(80):
        w = rng.multinomial(n, np.ones(n) / n, (250, 4))
        simulated = fold(w)
        for group, values in z["intervals"].items():
            d = []
            for label in values:
                p, v, a, b, k = label.split("/")
                i, j, left = [z["axes"][i].index(v0) for i, v0 in enumerate((p, v, a))]
                r = z["axes"][2].index(b)
                d.append(simulated[k][:, i, j, left] - simulated[k][:, i, j, r])
            stats[group].append(np.stack(d, axis=1))
    for group, values in z["intervals"].items():
        a = np.vstack(stats[group])
        assert a.shape == (20000, len(values))
        scale = a.std(axis=0, ddof=1)
        written = np.array(list(values.values()))
        diff = abs(a - written[:, 0])
        sorted_z = np.sort(np.max(diff / scale, axis=1))
        cutoff = sorted_z[int(np.ceil((len(a) - 1) * 0.95))]
        assert abs(cutoff - z["groups"][group]["critical"]) < 1.0e-8
        np.testing.assert_allclose(
            written[:, 1:], written[:, :1] + scale[:, None] * np.array([-cutoff, cutoff]), atol=1e-9, rtol=0
        )
        print(group, len(values), round(cutoff, 6))
    passed = []
    for key, record in z["intervals"]["main"].items():
        m = key.split("/")[-1]
        if m != "all":
            passed.append(record[1] > (-2.0 if m == "kept" else 0.0))
    assert len(passed) == 16 and all(passed)
    disagreement = np.mean([r["difference"] for r in rows], axis=0).mean(2)
    print("Changing a single answer relative to Price", np.round(100 * disagreement, 4).tolist())
    print("Break-even relative weight")
    limits = []
    for row in np.asarray(z["counts"]):
        e = np.asarray(z["values"])[len(limits)]
        d = e[:, 1] - e[:, 0]
        num = -row[:, 1].sum() * d[:, 1]
        den = row[:, 2].sum() * d[:, 2]
        print((num / den).round(6).tolist())
        limits.append((num / den).tolist())
    doc = dict(
        code=identity(__file__),
        result=PREVIOUS,
        checked=[hashof(r) for r in rows],
        contrasts=80,
        pass_count=16,
        differences=disagreement.tolist(),
        prices=limits,
    )
    commit(OUT / "summary.json", doc)
    print(hashof(doc))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("batch", "report"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.action == "report":
        recompute()
    else:
        assert 0 <= args.start < args.stride <= 24
        for i in range(args.start, data.BATCHES, args.stride):
            batch(i)
