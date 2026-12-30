"""Score alternative linkings trained with exactly the same observed labels."""

import argparse

import numpy as np

from . import qk_controls as extra
from . import qk_effect as original
from .assessment import identity
from .freeze import commit, hashof, load

q = extra.q
ROOT = extra.ROOT / "score"
ARMS = (*extra.METHODS, *extra.OTHERS)


def models(b):
    stamp = q.check()
    params = {}
    receipts = {}
    for t in q.TRIALS:
        base, _rep = q.pilot.fitted(q.pilot.PILOT, q.BACKEND, b, t, q.MAIN)
        root = hashof(_rep)
        for k in q.fit.METHODS:
            params[t, k] = base[k]
        for name in ARMS:
            file = extra.ROOT / "params" / str(b) / str(t) / f"{name}.json"
            r = load(file)
            assert r["header"] == dict(
                size=b, trial=t, arm=name, plan=stamp, record=root, code=identity(extra.__file__)
            )
            assert r["summary"]["reg"] == q.fit.REG
            v = np.asarray(r["weights"])
            assert v.shape == base["linked"].shape and np.isfinite(v).all()
            assert r["summary"].get("weights", hashof(v.tolist())) == hashof(v.tolist())
            params[t, name] = v
            receipts[f"{t}/{name}"] = identity(str(file))
    return params, receipts


def apply(b, part):
    params, refs = models(b)
    plan = q.check()
    for c in q.ORDER:
        baseline = load(q.output(part, b, c))
        src, old, parents = original.read(part, b, c)
        rows, docs = q.pilot.inputs(part, c)
        raw, meta = q.reader.inspect(b, q.BACKEND, part, c, docs)
        lens = np.asarray(meta["lengths"])
        assert meta["sha"] == baseline["features"] and baseline["plan"] == plan
        scores = q.pilot.apply_scores(raw, q.MAIN, params)
        preds = q.pilot.answers(docs, lens, scores)
        groups = {}
        for (t, k), z in preds.items():
            outcome = q.pilot.grade(rows, z)
            if k in q.fit.METHODS:
                assert outcome == baseline["results"][f"{q.MAIN}/{k}/{t}"]
            groups[f"{k}/{t}"] = outcome
        tag = dict(plan=plan, keys=refs, source=parents, code=identity(__file__), learn=identity(extra.__file__))
        values = {}
        _, idx = np.unique(src, return_inverse=True)
        for k in (*q.fit.METHODS, *ARMS):
            trials = np.array([groups[f"{k}/{t}"]["joint"] for t in q.TRIALS])
            grouped, active = original.reduce_values(trials, idx, int(max(idx)) + 1)
            assert active.all()
            if k in q.fit.METHODS:
                assert np.array_equal(trials, old[f"{q.MAIN}/{k}"][:, 0])
            values[k] = dict(
                seeds=grouped.mean(axis=0).tolist(), profile=float(grouped.mean()), raw=float(trials.mean())
            )
        linked_rate = values["linked"]["profile"]
        draws = np.asarray([values[k]["profile"] for k in extra.OTHERS])
        result = dict(
            tag=tag,
            observed=groups,
            metrics=values,
            mc=dict(
                minimum=float(draws.min()),
                maximum=float(draws.max()),
                mean=float(draws.mean()),
                std=float(draws.std(ddof=1)),
                not_lower=int((draws >= linked_rate - 1.0e-12).sum()),
            ),
        )
        commit(ROOT / part / f"{b}-{c}.json", result)
        print(
            part,
            b,
            c,
            "original",
            *(round(100 * values[k]["profile"], 2) for k in q.fit.METHODS),
            "shuffle",
            *[round(100 * result["mc"][k], 2) for k in ("minimum", "mean", "maximum")],
            "others",
            *(round(100 * values[k]["profile"], 2) for k in extra.METHODS),
            flush=True,
        )


def estimates(part):
    table = load(original.ROOT / (part + ".json"))
    assert table["plan"] == q.check() and table["versions"] == identity(original.__file__)
    cells = {}
    headers = {}
    raw = []
    masks = []
    metadata = {}
    pool = sorted(set(x["source"] for x in q.pilot.inputs(part, "main")[0]))
    n = len(pool)
    labels = {k: j for j, k in enumerate(pool)}
    for b in q.SIZES:
        _, refs = models(b)
        for c in q.ORDER:
            key = f"{b}/{c}"
            path = ROOT / part / f"{b}-{c}.json"
            item = load(path)
            assert item["tag"] == dict(
                plan=q.check(),
                keys=refs,
                source=table["files"][key],
                code=identity(__file__),
                learn=identity(extra.__file__),
            )
            headers[key] = identity(str(path))
            ids = np.asarray([labels[x["source"]] for x in q.pilot.inputs(part, c)[0][::4]])
            scores = item["observed"]

            def averaged(k, scores=scores):
                return np.array([scores[f"{k}/{t}"]["joint"] for t in q.TRIALS], dtype=float)

            linked = averaged("linked")
            baseline = {k: averaged(k) for k in extra.METHODS}
            baseline["MC"] = np.mean([averaged(k) for k in extra.OTHERS], axis=0)
            for k, v in baseline.items():
                x, mask = original.reduce_values(linked - v, ids, n)
                per_seed = x[mask].mean(0)
                raw.append(x.mean(1))
                masks.append(mask)
                metadata[f"{key}/{k}"] = dict(delta=float(per_seed.mean()), seeds=per_seed.tolist())
            cells[key] = dict(values={k: item["metrics"][k] for k in (*q.fit.METHODS, *extra.METHODS)}, mc=item["mc"])
    x = np.asarray(raw).T
    valid = np.asarray(masks, dtype=np.int32).T
    assert x.shape == (n, 48) and valid.shape == x.shape
    mu = x.sum(0) / valid.sum(0)
    np.testing.assert_allclose([z["delta"] for z in metadata.values()], mu, atol=1.0e-12)
    weights = np.random.default_rng(170941).multinomial(n, np.full(n, 1 / n), size=20000)
    samples = weights @ x / (weights @ valid)
    se = samples.std(0, ddof=1)
    active = se > 1.0e-12
    z = abs((samples[:, active] - mu[active]) / se[active]).max(axis=1)
    cut = float(np.quantile(z, 0.95, method="higher"))
    for i, (k, m) in enumerate(metadata.items()):
        m["lo"] = float(mu[i] - cut * se[i]) if active[i] else None
        m["hi"] = float(mu[i] + cut * se[i]) if active[i] else None
        if k.endswith(("MC", "self-all")):
            print(
                "paired minus",
                k,
                *[round(100 * t, 2) if t is not None else None for t in (m["delta"], m["lo"], m["hi"])],
                flush=True,
            )
    data = dict(cells=cells, effects=metadata, source=headers, critical=cut, code=identity(__file__), plan=q.check())
    commit(ROOT / (part + ".json"), data)
    print("critical", cut, hashof(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("score", "summary"))
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("--sizes", type=int, nargs="+", default=q.SIZES, choices=q.SIZES)
    a = p.parse_args()
    if a.mode == "score":
        for b in a.sizes:
            apply(b, a.part)
    else:
        estimates(a.part)
