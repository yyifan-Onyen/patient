"""Audit the extracted scores, then compare grouping with common source draws."""

import argparse
import itertools

import numpy as np

from . import qk_study as q
from .assessment import identity
from .freeze import commit, hashof, load

SIZES = q.SIZES
ORDER = q.ORDER
ROOT = q.ROOT / "estimates"
COMP = ("shuffle", "individual")


def read(part, b, c):
    path = q.output(part, b, c)
    doc = load(path)
    assert doc["plan"] == q.check() and (doc["part"], doc["size"], doc["condition"]) == (part, b, c)
    rows, notes = q.pilot.inputs(part, c)
    assert doc["rows"] == hashof(rows) and len(notes) == 2 * len(doc["sources"])
    assert doc["sources"] == [r["source"] for r in rows[::4]]
    feat, info = q.reader.inspect(b, q.BACKEND, part, c, notes)
    assert len(feat) > 0 and doc["features"] == info["sha"]
    src = np.asarray(doc["sources"])
    scores = {}
    tags = set()
    for form in q.fit.VIEWS:
        arms = list(q.fit.METHODS)
        if form != "stack":
            arms.append("head")
        if form == q.MAIN:
            arms.extend(q.CONTROLS)
        for k in arms:
            x = []
            for t in q.TRIALS:
                name = f"{form}/{k}/{t}"
                tags.add(name)
                r = doc["results"][name]
                good = np.array(r["hit"], dtype=np.int8)
                outside = np.array(r["outside"], dtype=np.int8)
                joint = np.array(r["joint"], dtype=np.int8)
                assert len(joint) == len(src) and len(good) == len(outside) == len(notes)
                assert set(good) <= {0, 1} and set(outside) <= {0, 1} and not np.any(outside * good)
                assert np.array_equal(joint, good[::2] * good[1::2])
                x.append((joint, good.reshape(-1, 2).mean(axis=1), outside.reshape(-1, 2).mean(axis=1)))
            scores[f"{form}/{k}"] = np.asarray(x)
    assert tags == set(doc["results"])
    return (
        src,
        scores,
        dict(result=identity(str(path)), features=doc["features"], usage={k: info.get(k) for k in ("cost", "replica")}),
    )


def reduce_values(x, ids, n):
    assert x.shape[-1] == len(ids)
    mass = np.zeros((n, *x.shape[:-1]))
    np.add.at(mass, ids, x.transpose(-1, *range(x.ndim - 1)))
    counts = np.bincount(ids, minlength=n)
    w = counts.reshape((len(counts),) + (1,) * (x.ndim - 1))
    return mass / np.maximum(1, w), counts > 0


def effects(part):
    sources = sorted(set(r["source"] for r in q.pilot.inputs(part, "main")[0]))
    index = {s: j for j, s in enumerate(sources)}
    n = len(index)
    assert n == (240 if part == "test" else 60)
    summary = {}
    files = {}
    delta = []
    records = {}
    active = []
    for b, c in itertools.product(SIZES, ORDER):
        key = f"{b}/{c}"
        src, scores, meta = read(part, b, c)
        ids = np.array([index[x] for x in src])
        files[key] = meta
        names = {}
        means = {}
        for label, x in scores.items():
            prof, use = reduce_values(x, ids, n)
            by_condition = prof[use].mean(axis=0)
            assert by_condition.shape == (3, 3)
            names[label] = dict(
                solved=x[:, 0, :].sum(axis=-1, dtype=int).tolist(),
                seeds=by_condition[:, 0].tolist(),
                profile=by_condition.mean(axis=0).tolist(),
                pooled=x.mean(axis=(0, 2)).tolist(),
            )
            means[label] = prof
        summary[key] = dict(n=len(ids), profiles=int(use.sum()), values=names)
        target = f"{q.MAIN}/linked"
        for alt in COMP:
            other = f"{q.MAIN}/{alt}"
            obs = scores[target][:, 0, :] - scores[other][:, 0, :]
            v = means[target][:, :, 0] - means[other][:, :, 0]
            np.testing.assert_allclose(v, reduce_values(obs, ids, n)[0], atol=1e-12)
            per_trial = v[use].mean(axis=0)
            diff = float(per_trial.mean())
            stats = dict(
                delta=diff,
                seeds=per_trial.tolist(),
                positive=int((obs > 0).sum()),
                negative=int((obs < 0).sum()),
                by_episode=float(obs.mean()),
                changing_sources=int(np.count_nonzero(abs(v.sum(1)) > 1e-9)),
            )
            records[f"{key}/{alt}"] = stats
            delta.append(v.mean(axis=1))
            active.append(use.astype(int))
    x = np.array(delta).T
    eligible = np.array(active).T
    assert x.shape == (n, 16)
    mu = x.sum(axis=0) / eligible.sum(axis=0)
    np.testing.assert_allclose([r["delta"] for r in records.values()], mu, atol=1e-13)
    # Resample the same profiles across all readers, conditions and sizes.
    # A profile absent from a condition carries no weight in that condition.
    rng = np.random.default_rng(q.SEED)
    mult = rng.multinomial(n, np.full(n, 1 / n), size=q.PASSES)
    denom = mult @ eligible
    assert denom.min() > 0
    boot = (mult @ x) / denom
    sigma = boot.std(axis=0, ddof=1)
    good = sigma > 1e-12
    assert good.any()
    z = np.max(abs((boot[:, good] - mu[good]) / sigma[good]), axis=1)
    cutoff = float(np.quantile(z, 0.95, method="higher"))
    for i, (name, r) in enumerate(records.items()):
        se = float(sigma[i])
        d = r["delta"]
        r.update(
            se=se,
            degenerate=not bool(good[i]),
            lo=d - cutoff * se if good[i] else None,
            hi=d + cutoff * se if good[i] else None,
        )
        print(
            part,
            name,
            "delta",
            round(100 * d, 3),
            "se",
            round(100 * se, 3),
            "band",
            [(None if r[k] is None else round(100 * r[k], 3)) for k in ("lo", "hi")],
            flush=True,
        )
    table = dict(
        split=part,
        sources=n,
        estimates=summary,
        effects=records,
        files=files,
        critical=cutoff,
        plan=q.check(),
        versions=identity(__file__),
    )
    commit(ROOT / (part + ".json"), table)
    print("verified", part, n, "critical", cutoff, hashof(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    effects(p.parse_args().part)
