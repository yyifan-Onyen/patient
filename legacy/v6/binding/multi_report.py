"""Blind-to-label receipts, published metrics and crossed uncertainty estimates."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from . import multi_model as model
from . import multi_plan as plan
from . import multi_predict as runner
from . import multi_reference as reference
from . import multi_source as d
from .assessment import identity
from .freeze import commit, hashof, load

OUT = d.RUN / "unblinded"


@lru_cache(maxsize=1)
def receipts():
    seal = plan.verify()
    pack = {}
    for s in d.SEEDS:
        receipt = load(runner.OUT / s / "receipt.json")
        assert set(receipt) == set(runner.variants(s))
        rows = {}
        for arm, h in receipt.items():
            doc = load(runner.dest(s, arm))
            assert hashof(doc) == h and doc["stamp"] == seal and doc["method"] == arm and doc["seed"] == s
            rows[arm] = doc["answers"]
        pack[s] = rows
    return pack


def targets():
    receipts()
    source = d.resources()
    labels = np.array([[source.label(s, t) for t in source.ids["test"]] for s in d.SEEDS])
    assert labels.shape == (len(d.SEEDS), d.SPLITS["test"], d.NQ)
    return labels


def score(p, mask, y):
    """Use official metric functions even for out-of-vocabulary predictions."""
    if np.all(p >= 0):
        return reference.results(p, mask, y)
    pick, sel, qs, truth = [], [], [], []
    for i, j in np.ndindex(p.shape):
        key = d.QUESTIONS[j]
        qs.append(key)
        truth.append(d.SPACES[j][y[i, j]])
        answer = d.SPACES[j][p[i, j]] if p[i, j] >= 0 else "__invalid__"
        pred = reference.Prediction(answer, False)
        pick.append(pred)
        refusal = reference.Prediction(reference.SKIP_SENTINEL, True, raw_answer=answer)
        sel.append(pred if mask[i, j] else refusal)
    r = reference.metrics
    forced = r.forced_accuracy_macro(pick, truth, qs)
    coverage = r.coverage(sel)
    selective = r.selective_accuracy_macro(sel, truth, qs)
    micro = r.selective_accuracy_micro(sel, truth)
    return dict(
        forced=forced,
        coverage=coverage,
        selective=selective,
        micro=micro,
        f05=r.f_beta_selective_macro(selective, coverage, forced, beta=0.5),
    )


def collect():
    runs = receipts()
    y = targets()
    metrics = defaultdict(list)
    hits = defaultdict(list)
    for t, s in enumerate(d.SEEDS):
        data = runs[s]
        for method in runner.variants(s):
            doc = data[method]
            pred, keep = np.array(doc["pred"]), np.array(doc["keep"])
            assert pred.shape == keep.shape == y[t].shape and keep.dtype == bool
            correct = pred == y[t]
            hits[method].append(correct)
            result = score(pred, keep, y[t])
            np.testing.assert_allclose(
                [correct.mean(), keep.mean(), correct[keep].mean()],
                [result[k] for k in ("forced", "coverage", "micro")],
            )
            if doc["extra"].get("prob"):
                prob = np.asarray(doc["extra"]["prob"])
                np.testing.assert_allclose(prob.sum(-1), 1.0, rtol=1.0e-7)
                assert np.array_equal(prob.argmax(-1), pred)
            result.update(empty=int((~keep.any(axis=0)).sum()), invalid=int((pred < 0).sum()))
            metrics[method].append(result)
    hits = {k: np.array(v, dtype=float) for k, v in hits.items()}
    hits[plan.PERMUTED] = np.mean([hits[m] for m in model.random_maps()], axis=0)
    metrics[plan.PERMUTED] = [
        {k: float(np.mean([metrics[name][i][k] for name in model.random_maps()])) for k in record}
        for i, record in enumerate(metrics[model.PRIMARY])
    ]
    return y, hits, dict(metrics)


def summary(metrics, hits):
    out = {}
    for name, data in metrics.items():
        values = {k: float(np.mean([row[k] for row in data])) for k in data[0]}
        assert abs(values["forced"] - hits[name].mean()) < 1e-12
        out[name] = dict(scores=values, individual=data, per_question=hits[name].mean((0, 1)).tolist())
        if name not in model.random_maps():
            print(
                name,
                *[round(100 * values[k], 3) for k in ("forced", "selective", "coverage", "f05")],
                "invalid",
                int(sum(t["invalid"] for t in data)),
                "empty",
                int(sum(t["empty"] for t in data)),
            )
    return out


def uncertainty(hits):
    active = plan.contrasts()
    rng = np.random.default_rng(plan.RNG)
    n = d.SPLITS["test"]
    draws = plan.RESAMPLES

    def weights():
        return rng.multinomial(n, np.ones(n) / n, size=draws) / n

    shared = weights()
    # [seed, persona, contrast], already averaged over queries.
    diffs = np.stack([(hits[m] - hits[b]).mean(-1) for m, b in active], axis=2)
    assert diffs.shape == (len(d.SEEDS), n, len(active))
    centers = diffs.mean((0, 1))
    draws_common = shared @ diffs.mean(0)
    draws_independent = np.mean([weights() @ bit for bit in diffs], axis=0)
    spread = draws_common.std(axis=0, ddof=1)
    seen = spread > 1.0e-12
    centered = draws_common[:, seen] - centers[None, seen]
    statistic = np.max(np.abs(centered / spread[None, seen]), axis=1)
    cutoff = float(np.quantile(statistic, 0.95, method="higher"))
    bands = []
    for j, (m, b) in enumerate(active):
        band = None
        if seen[j]:
            band = [float(centers[j] + s * spread[j] * cutoff) for s in (-1, 1)]
        row = dict(
            a=m,
            b=b,
            estimate=float(centers[j]),
            simultaneous=band,
            pointwise=np.quantile(draws_common[:, j], [0.025, 0.975]).tolist(),
            independent=np.quantile(draws_independent[:, j], [0.025, 0.975]).tolist(),
            by_seed=diffs[:, :, j].mean(1).tolist(),
            by_question=(hits[m] - hits[b]).mean((0, 1)).tolist(),
            cluster_sd=float(spread[j]),
        )
        bands.append(row)
        print(m, b, np.round(100 * np.array([row["estimate"], *(band or [])]), 3).tolist())
    return dict(cutoff=cutoff, comparisons=bands)


def report():
    y, hits, metrics = collect()
    main = summary(metrics, hits)
    intervals = uncertainty(hits)
    doc = dict(
        version=identity(__file__),
        plan=plan.verify(),
        targets=hashof(y.tolist()),
        outputs={s: hashof(load(runner.OUT / s / "receipt.json")) for s in d.SEEDS},
        estimates=main,
        intervals=intervals,
        questions=d.QUESTIONS,
    )
    key = hashof(doc)
    commit(OUT / (key + ".json"), doc)
    print("report", key)


if __name__ == "__main__":
    report()
