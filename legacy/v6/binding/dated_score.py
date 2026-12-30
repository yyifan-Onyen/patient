"""Paired testing by population batch, and a separate released-person analysis."""

import argparse

import numpy as np

from . import dated_cohort as env
from . import dated_predict as f
from . import diary_metrics as risk
from . import month_estimate as old
from . import multi_kernel as mk
from . import multi_reference as ref
from . import multi_source as data
from .freeze import commit, hashof, load

NBOOT = 30000
SEED = 179043
ROOT = env.OUT / "audit"
Q = data.QUESTIONS
SCORE = ("forced", "published", "aggregated", "coverage", "precision", "retained", "pooled")
MAIN = ("accuracy", "four")
INFO = (*old.GROUPS, "brier", "full")
DAILY = (
    "daily hits",
    "daily square loss",
    "individually right",
    "monthly right with day error",
    "perfect days",
    "perfect days and monthly right",
)
# Each entry selects the monthly answer used for the last four columns.
MAP = ("F1", "D1", "G2", "B2", "G1", "A1", "Ctrl2", "E1", "F3", "A2", "Ctrl1")


def contrasts():
    pairs = [(f.LOCAL, q) for q in f.ARMS if q != f.LOCAL] + [(f.ANON, f.NOVEL)]
    return [(u, v, m) for u, v in pairs for m in MAIN]


def issued():
    return [(f.LOCAL, q, m) for q in f.ARMS if q != f.LOCAL for m in SCORE[:3]]


def adjusted(tests, observed, draws):
    assert observed.shape == (len(tests),) and draws.shape == (NBOOT, len(tests))
    sd = draws.std(0, ddof=1)
    active = sd > 1.0e-12
    z = np.zeros_like(draws)
    z[:, active] = (draws[:, active] - observed[active]) / sd[active]
    maximum = np.abs(z).max(1)
    c = float(np.quantile(maximum, 0.95, method="higher"))
    intervals = []
    for (left, right, metric), effect, se, valid in zip(tests, observed, sd, active, strict=True):
        lo, hi = effect - c * se, effect + c * se
        intervals.append(
            dict(
                left=left,
                right=right,
                metric=metric,
                estimate=float(effect),
                interval=[float(lo), float(hi)] if valid else None,
                se=float(se),
            )
        )
    return dict(draws=NBOOT, critical=c, comparisons=intervals)


def day_scores(raw, states, ok):
    """Audit the conditional Bernoulli channels only on applicable days."""
    assert raw.shape == states.shape == (env.OBS, len(env.DAILY), 30)
    assert ok.shape == (env.OBS, len(Q))
    applicable = np.ones_like(states, bool)
    applicable[:, 1] = states[:, 0]
    applicable[:, 2] = states[:, 0]
    applicable[:, 4] = states[:, 3]
    applicable[:, 6, :-7] = False
    applicable[:, 10, :-7] = False
    mismatch = ((raw >= 0.5) != states) & applicable
    any_error = mismatch.any(2)
    monthly = ok[:, [Q.index(k) for k in MAP]]
    n = applicable.sum((0, 2))
    d = np.full_like(n, len(raw))
    hit = monthly.sum(0)
    success = (~any_error).sum(0)
    pairs = np.stack(
        [
            (n - mismatch.sum((0, 2)), n),
            (((raw.astype(float) - states) ** 2 * applicable).sum((0, 2)), n),
            (hit, d),
            ((any_error & monthly).sum(0), hit),
            (success, d),
            ((~any_error & monthly).sum(0), d),
        ],
        axis=1,
    )
    return pairs.transpose(2, 1, 0)


def classify(y, pred, keep, probs):
    correct = pred == y
    metrics = risk.reduce(len(y), keep.sum(0), (keep & correct).sum(0), correct.sum(0))
    scores = {k: float(metrics[k]) for k in SCORE}
    scores["brier"] = float(((probs.astype(float) - mk.labels(y)) ** 2).sum(-1).mean())
    scores["hits"] = correct.sum(0).tolist()
    scores["answered"] = keep.sum(0).tolist()
    scores["kept_hits"] = (keep & correct).sum(0).tolist()
    return scores


def score(b, sig, seal):
    path = ROOT / f"wave-{b}.json"
    record = f.retrieve(b, sig)
    stamp = dict(version=sig, receipts=seal, batch=b, source=hashof(record))
    if not path.exists():
        rows, info, *out = env.obtain(b, score=True)
        assert record["info"] == info
        n = len(rows)
        result = record["result"]
        table = {}
        if b >= 0:
            inv, truth, states = out
            votes = data.encode([row[1] for row in rows])[inv].reshape(*truth.shape, data.NS)
            masks = old.conditions(truth, votes)
            assert truth.shape == (env.N, 2, 2, len(Q))
            y = truth.reshape(-1, len(Q))
        else:
            y = out[0]
            inv = np.arange(n)
        for name in f.ARMS:
            pred, keep, probs = (z[inv] for z in f.arrays(result["systems"][name], n))
            metrics = classify(y, pred, keep, probs)
            if b < 0:
                official = ref.results(pred, keep, y)
                np.testing.assert_allclose(
                    [official[k] for k in ("forced", "f05", "coverage")],
                    [metrics[k] for k in ("forced", "published", "coverage")],
                    atol=1.0e-10,
                )
            else:
                counts = old.counts(truth, pred.reshape(truth.shape), keep.reshape(truth.shape), masks)
                metrics["observations"] = np.concatenate(
                    [counts, [[metrics["brier"] * y.size, y.size], [int(np.all(pred == y, axis=1).sum()), n]]]
                ).tolist()
                eligible = masks["four"]
                complete = (pred.reshape(truth.shape) == truth).all((1, 2))
                metrics["changed"] = eligible.sum(0).tolist()
                metrics["changed_success"] = (eligible & complete).sum(0).tolist()
                if name in f.LATENT:
                    trajectory = f.read(result["day"][name], (n, len(env.DAILY), 30), "<f4")[inv]
                    metrics["daily"] = day_scores(trajectory, states, pred == y).tolist()
            table[name] = metrics
        commit(path, dict(stamp=stamp, table=table))
    z = load(path)
    assert z["stamp"] == stamp and set(z["table"]) == set(f.ARMS)
    print("scored", b, hashof(z)[:16], flush=True)
    return z


def weights():
    z = np.zeros((NBOOT, env.BATCHES))
    rng = np.random.default_rng(SEED)
    for s in data.SEEDS:
        keys = [b for b in range(env.BATCHES) if env.fit(b) == s]
        n = len(keys)
        z[:, keys] = rng.multinomial(n, np.ones(n) / n, size=NBOOT)
    return z


def pool(fresh):
    observations = np.array([[row["table"][arm]["observations"] for arm in f.ARMS] for row in fresh])
    assert observations.shape == (env.BATCHES, len(f.ARMS), len(INFO), 2)
    assert np.all(observations[:, :, 0, 1] == env.OBS * len(Q))
    assert np.all(observations[:, :, 1, 1] > 0)
    tests = contrasts()
    sampling = weights()
    cols = []
    for left, right, metric in tests:
        j = INFO.index(metric)
        a, b = (observations[:, f.ARMS.index(key), j] for key in (left, right))
        assert np.array_equal(a[:, 1], b[:, 1])
        delta = a[:, 0] - b[:, 0]
        cols.append((delta.sum() / a[:, 1].sum(), (sampling @ delta) / (sampling @ a[:, 1])))
    inference = adjusted(tests, np.asarray([x for x, _ in cols]), np.column_stack([z for _, z in cols]))
    scores = {}
    for name, rows in zip(f.ARMS, observations.transpose(1, 0, 2, 3), strict=True):
        summary = rows.sum(0)
        vals = {k: float(v[0] / v[1]) for k, v in zip(INFO, summary, strict=True)}
        values = [z["table"][name] for z in fresh]
        per_edition = [[np.sum(rows[j::4, c, 0]) / np.sum(rows[j::4, c, 1]) for c in (0, 1)] for j in range(4)]
        details = {k: np.sum([z[k] for z in values], axis=0).tolist() for k in ("hits", "changed", "changed_success")}
        mean = {k: float(np.mean([r[k] for r in values])) for k in SCORE}
        distribution = dict()
        if name in f.LATENT:
            ds = np.sum([r["daily"] for r in values], axis=0)
            assert ds.shape == (len(env.DAILY), len(DAILY), 2)
            distribution = dict(zip(env.DAILY, ds.tolist(), strict=True))
        scores[name] = dict(
            pooled=vals,
            totals=summary.tolist(),
            questions=details,
            batch_mean=mean,
            daily=distribution,
            editions=np.asarray(per_edition).tolist(),
        )
    return dict(tests=inference, scores=scores)


def earlier(signed):
    """Preserve all four releases of each synthetic person in a resample."""
    rng = np.random.default_rng(SEED + 1)
    n = env.N
    w = rng.multinomial(n, np.ones(n) / n, size=NBOOT).astype(float)
    series = {}
    scores = {}
    truth = np.stack([env.obtain(b, score=True)[2] for b in range(-4, 0)])
    records = [f.retrieve(b, signed) for b in range(-4, 0)]
    for name in f.ARMS:
        a = [f.arrays(v["result"]["systems"][name], n) for v in records]
        pred, keep, p = (np.stack(v) for v in zip(*a, strict=True))
        correct = pred == truth
        arrays = (keep, keep & correct, correct)
        base = risk.reduce(n, *(m.sum(1) for m in arrays))
        allscores = {k: base[k].tolist() for k in SCORE}
        scores[name] = dict(
            overall={k: float(np.mean(v)) for k, v in allscores.items()},
            individual=allscores,
            hits=correct.sum((0, 1)).tolist(),
            answered=keep.sum((0, 1)).tolist(),
            kept_hits=(keep & correct).sum((0, 1)).tolist(),
            cuts=[q["result"]["training"]["cuts"].get(name) for q in records],
            brier=float(((p.astype(float) - mk.labels(truth)) ** 2).sum(-1).mean()),
        )
        reps = risk.reduce(n, *(w @ m for m in arrays))
        series[name] = {k: reps[k].mean(0) for k in SCORE[:3]}
    tests = issued()
    obs = np.array([scores[a]["overall"][m] - scores[b]["overall"][m] for a, b, m in tests])
    zz = np.column_stack([series[a][m] - series[b][m] for a, b, m in tests])
    return dict(tests=adjusted(tests, obs, zz), scores=scores)


def report(sig, seal):
    records = []
    for idx in range(-4, env.BATCHES):
        item = load(ROOT / f"wave-{idx}.json")
        assert item["stamp"] == dict(version=sig, receipts=seal, batch=idx, source=hashof(f.retrieve(idx, sig)))
        records.append(item)
    bundle = dict(version=sig, receipts=seal, files=hashof(records), official=earlier(sig), synthetic=pool(records[4:]))
    commit(env.OUT / "metrics.json", bundle)
    for k in f.ARMS:
        released = bundle["official"]["scores"][k]["overall"]
        new = bundle["synthetic"]["scores"][k]["pooled"]
        print(
            k, *(round(x * 100, 3) for x in (released["forced"], released["published"], new["accuracy"], new["four"]))
        )
    print(hashof(bundle))


if __name__ == "__main__":
    from . import dated_lock as lock

    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["score", "report"])
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stride", type=int, default=1)
    args = cli.parse_args()
    code, bank = lock.verify(), lock.sealed()
    if args.mode == "report":
        report(code, bank)
    else:
        assert 0 <= args.start < args.stride <= env.BATCHES
        for j in range(-4 + args.start, env.BATCHES, args.stride):
            score(j, code, bank)
