"""Exploratory crossed verification on observed profiles with identical votes.

The primary experiment was complete when this protocol was conceived. No
method is refit. This diagnostic must not be described as confirmatory.
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from time import monotonic

import numpy as np

from . import multi_model as md
from . import multi_plan as plan
from . import multi_report as result
from . import multi_source as d
from .assessment import identity
from .freeze import commit, hashof

MEAN = "probability-mean"
TARGETS = (
    md.PRIMARY,
    md.MARGINAL,
    plan.PERMUTED,
    MEAN,
    "DSNBF-direct",
    "DSNBF-extracted",
    "answer-grid-direct",
    "answer-grid-extracted",
)


def routing():
    raw = result.receipts()
    truth = result.targets()
    prob = np.array([[raw[s][m]["extra"]["prob"] for s in d.SEEDS] for m in md.random_maps()])
    assert prob.shape == (len(md.SHIFTS), *truth.shape, 4)
    forced = prob.mean(0).argmax(-1)
    hits = {
        k: np.array([raw[s][k]["pred"] for s in d.SEEDS]) == truth for k in TARGETS if k not in (MEAN, plan.PERMUTED)
    }
    hits[MEAN] = forced == truth
    hits[plan.PERMUTED] = prob.argmax(-1) == truth[None]
    return truth, {k: (hits[k] if hits[k].ndim == 4 else hits[k][None]) for k in TARGETS}


def tables(route):
    # Build identities on full unnormalized source tuples. Two votes
    # outside a vocabulary are not necessarily identical.
    source = d.resources()
    names = list(source.ids["test"])
    scenarios = []
    for s in d.SEEDS:
        rows = []
        for t in names:
            record = source.atom(s, t, route)
            rows.append([tuple(record[q][name] for name in d.SOURCES) for q in d.QUESTIONS])
        scenarios.append(rows)
    return scenarios


def collision(masks, y, source):
    a = np.zeros_like(y)
    success = 0
    counts = 0
    full = Counter()
    whole = 0
    for seed, bundle in enumerate(source):
        for all_rows in bundle:
            full[(seed, tuple(all_rows))] += 1
        for q in range(d.NQ):
            grouped = defaultdict(list)
            for i, line in enumerate(bundle):
                grouped[line[q]].append(i)
            for group in grouped.values():
                counts += 1
                pairs = list(combinations(group, 2))
                labels = y[seed, group, q]
                success += max(Counter(labels).values())
                a[seed, group, q] = len(group)
                for i, j in pairs:
                    if y[seed, i, q] != y[seed, j, q]:
                        masks[seed, q, i, j] = True
                        masks[seed, q, j, i] = True
                        if bundle[i] == bundle[j]:
                            whole += 1
    assert a.min() >= 1
    return dict(
        row_oracle=success / y.size,
        row_groups=counts,
        unique_rows=int((a == 1).sum()),
        full_grid_repeated=int(sum(n > 1 for n in full.values())),
        full_grid_pairs=whole,
    )


def pair_matrix(y, hits, source):
    t, n, c = y.shape
    masks = np.zeros((t, c, n, n), dtype=bool)
    oracle = collision(masks, y, source)
    assert np.all(masks == masks.swapaxes(-1, -2)) and masks.sum() % 2 == 0
    eligible = masks.astype(float).sum(axis=0) * 0.5
    matrices = {"den": eligible}
    for k, solved in hits.items():
        v = solved.transpose(0, 1, 3, 2).astype(float)
        by_seed = np.einsum("rsqi,rsqj->sqij", v, v, optimize=True) / len(v)
        # One pass through all eligible pairs, preserving a common seed
        # of the rule on both of its inputs.
        matrices[k] = (masks * by_seed).sum(0) * 0.5
        assert np.all(matrices[k] <= eligible + 1e-8)
    # Independent check without summing all pair-indicator matrices.
    for k in (md.PRIMARY, plan.PERMUTED):
        total = np.zeros(c)
        for s, examples in enumerate(source):
            for j in range(c):
                group = defaultdict(list)
                for ix, e in enumerate(examples):
                    group[e[j]].append(ix)
                for members in group.values():
                    labels = y[s, members, j]
                    hit = hits[k][:, s, members, j]
                    all_hits = hit.sum(1)
                    pairs = all_hits**2
                    for value in set(labels):
                        pairs -= hit[:, labels == value].sum(1) ** 2
                    total[j] += pairs.mean() / 2.0
        np.testing.assert_allclose(total, matrices[k].sum((1, 2)), atol=1e-8)
    return matrices, oracle


def project(weights, mats):
    """Quadratic form with integer multiplicities for repeated people."""
    n = weights.shape[1]
    row, col = np.triu_indices(n, k=1)
    upper = 2.0 * np.stack([x[:, row, col] for x in mats.values()])
    used = upper[0].sum(0) > 0
    matrix = upper[:, :, used].reshape(-1, used.sum()).T.copy()
    row, col = row[used], col[used]
    batches = []
    for j in range(0, len(weights), 256):
        chunk = weights[j : j + 256]
        a = (chunk[:, row] * chunk[:, col]) @ matrix
        batches.append(a.reshape(len(a), len(mats), d.NQ))
    scores = np.concatenate(batches)
    assert np.all(scores[:, 0].sum(1) > 0)
    return {key: scores[:, i] for i, key in enumerate(mats)}


def describe(mats, weights):
    values = project(weights, mats)
    count = values.pop("den")
    support = count[0] > 0
    missing = (count[:, support] == 0).any(1)

    def macro(p):
        return np.divide(
            p[:, support], count[:, support], out=np.full_like(p[:, support], np.nan), where=count[:, support] > 0
        ).mean(1)

    primary = macro(values[md.PRIMARY])
    ratio = values[md.PRIMARY].sum(1) / count.sum(1)
    report = {}
    for method, correct in values.items():
        pooled = correct.sum(1) / count.sum(1)
        cv = macro(correct)
        diff = (primary - cv)[~missing]
        full = ratio - pooled
        report[method] = dict(
            macro=float(cv[0]),
            paired_valid=len(diff) - 1,
            macro_gap=float(diff[0]),
            macro_band=np.quantile(diff[1:], [0.025, 0.975]).tolist(),
            micro=float(pooled[0]),
            micro_gap=float(full[0]),
            micro_band=np.quantile(full[1:], [0.025, 0.975]).tolist(),
            scores=correct[0].tolist(),
        )
        print(
            method,
            round(100 * cv[0], 2),
            round(100 * pooled[0], 2),
            np.round(100 * np.quantile(full[1:], [0.025, 0.975]), 2).tolist(),
            flush=True,
        )
    return dict(
        pairs=count[0].tolist(),
        n_pairs=int(count[0].sum()),
        questions=int(support.sum()),
        empty_draws=int(missing.sum()),
        out=report,
    )


def run(steps):
    y, hits = routing()
    seed = 513449
    rng = np.random.default_rng(seed)
    n = y.shape[1]
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=steps)])
    report = {}
    for route in ("direct", "extracted"):
        tic = monotonic()
        mats, oracle = pair_matrix(y, hits, tables(route))
        print(route, oracle["row_oracle"], int(mats["den"].sum()), flush=True)
        outcome = describe(mats, weights)
        print(
            "support",
            outcome["questions"],
            "empty draws",
            outcome["empty_draws"],
            round(monotonic() - tic, 1),
            flush=True,
        )
        report[route] = outcome | oracle
    main = hits[md.PRIMARY][0].mean((0, 2))
    mean = hits[MEAN][0].mean((0, 2))
    gap = (weights @ (main - mean)) / n
    control = dict(
        accuracy=float(mean.mean()), change=float(gap[0]), band=np.quantile(gap[1:], [0.025, 0.975]).tolist()
    )
    print("ensemble control", control)
    doc = dict(
        plan=plan.verify(), code=identity(__file__), controls=report, bootstrap=steps, seed=seed, ensemble=control
    )
    key = hashof(doc)
    commit(result.OUT / "pairs" / f"{key}.json", doc)
    print("pairs", key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=20000)
    run(parser.parse_args().draws)
