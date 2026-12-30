"""Post hoc equal-coverage comparison on previously recorded public data.

Every release and question retains exactly the requested fraction of
profiles. Confidence is the top-two margin, with equal treatment of ties.
A ranking is an evaluation device, not an individual abstention rule.
"""

from argparse import ArgumentParser
from itertools import pairwise, permutations

import numpy as np

from . import multi_model as model
from . import multi_plan as plan
from . import multi_report as report
from . import multi_source as data
from .assessment import identity
from .freeze import commit, hashof, load

BASE = data.RUN / "fixed-coverage"
RECEIPT = BASE / "design.json"
N = data.SPLITS["test"]
DRAWS = 10000
RNG = 702183
CHECK = (30, 60, 90, 96, 108, 120)
RANK = ("margin", "max")
CONTROLS = tuple(
    (model.PRIMARY, k) for k in (model.MARGINAL, plan.PERMUTED, "DSNBF-direct", "DSNBF-extracted")
) + tuple((model.ATOMS + "-" + k, "DSNBF-" + k) for k in ("direct", "extracted"))
SYSTEMS = tuple(dict.fromkeys(k for pair in CONTROLS for k in pair))
COLS = (*CHECK, "mean")


def register(create=False):
    z = report.receipts()
    args = dict(
        parent=plan.verify(),
        methods=SYSTEMS,
        contrasts=CONTROLS,
        counts=CHECK,
        aggregate="Arithmetic mean over 1..120 answered",
        sort=RANK,
        code=identity(__file__),
        raw={s: hashof(z[s]) for s in data.SEEDS},
        inspect="Post hoc. We saw the official and reproduced metrics, individual forced scores by topic, "
        "the matched vote challenge and selection proportions. No matched coverage curves had been computed.",
        question="Does the forced accuracy gap persist after equalizing answer rates for every question? "
        "Report selective accuracy among the k most confident cases in each release and question. "
        "Weight all 72 question-release cells equally. Evaluate confidence by the margin and then by max probability. "
        "Include cases ineligible for the original abstention gate. Ties receive equal fractional credit. "
        "These ordered rates require access to test confidence distributions and are not a deployed gate.",
        uncertainty="For the margin only, draw the same 120 profile indices across all models, questions, "
        "releases and random date maps. Recompute the threshold for each sample. "
        "Simultaneous 95 percent intervals for 6 by 7 paired comparisons via the largest standardized deviation. "
        "Exploratory, conditional on training. No model selection.",
        samples=DRAWS,
        seed=RNG,
    )
    if create and not RECEIPT.exists():
        assert not (BASE / "curves.json").exists()
        commit(RECEIPT, args)
    assert hashof(args) == hashof(load(RECEIPT))
    return hashof(args)


def cut(weights, conf, hit, targets):
    """Expected accuracy after k ranked answers for a single question.

    Each row of weights denotes a separate profile bootstrap sample.
    Within equal-confidence blocks the order is uniformly random.
    """
    assert weights.ndim == 2
    count = weights.shape[1]
    assert conf.shape == hit.shape == (count,)
    order = np.argsort(-conf, kind="stable")
    levels = conf[order]
    measure = weights[:, order]
    correct = measure * hit[order][None, :]
    if np.all(levels[1:] != levels[:-1]):
        sizes = measure
        solved = correct
    else:
        starts = np.r_[0, np.flatnonzero(levels[1:] != levels[:-1]) + 1]
        sizes = np.add.reduceat(measure, starts, axis=1)
        solved = np.add.reduceat(correct, starts, axis=1)
    m = np.cumsum(sizes, axis=1, dtype=np.int32)
    t = np.cumsum(solved, axis=1, dtype=np.int32)
    prev = m - sizes
    okay = t - solved
    assert (m[:, -1] == count).all()
    rates = solved / np.maximum(1, sizes)
    # For a tied block starting after c predictions with a successes,
    # average accuracy at rank k is r + (a - c*r)/k for within-block rate r.
    adj = okay - prev * rates
    h = np.r_[0.0, np.cumsum(1.0 / np.arange(1, count + 1))]
    area = (solved + adj * (h[m] - h[prev])).sum(1) / count
    # Find all requested ranks in the variable-width cumulative rows.
    shift = (count + 1) * np.arange(len(m))
    flat = (m + shift[:, None]).ravel()
    idx = np.searchsorted(flat, shift[:, None] + np.asarray(targets))
    curve = rates.ravel()[idx] + adj.ravel()[idx] / np.asarray(targets)[None, :]
    return np.column_stack([curve, area])


def test():
    # Compare the formula to a direct enumeration for unsorted scores
    # with duplicated profiles, ties at both ends and missing groups.
    conf = np.array([0.4, 0.2, 0.4, 0.1, 0.2, 0.4])
    hit = np.array([1, 0, 0, 1, 1, 1])
    rng = np.random.default_rng(9681)
    w = np.vstack([np.ones((1, 6), dtype=int), rng.multinomial(6, np.ones(6) / 6, size=29)])
    required = np.arange(1, 7)
    for values in (conf, np.array([0.1] * 6), np.arange(6, dtype=float)):
        result = cut(w, values, hit, required)
        for j, counts in enumerate(w):
            ids = np.repeat(np.arange(6), counts)
            totals = []
            for p in permutations(ids):
                if any(values[i] < values[k] for i, k in pairwise(p)):
                    continue
                totals.append(np.cumsum(hit[list(p)]) / required)
            row = np.mean(totals, axis=0)
            np.testing.assert_allclose(result[j], np.r_[row, row.mean()], atol=1.0e-12)
    print("Ties, omitted levels, repeated people and integrated scores agree with enumeration.")


def values(m):
    return model.random_maps() if m == plan.PERMUTED else (m,)


def ready(mode):
    raw = report.receipts()
    y = report.targets()
    rs = {}
    for key in SYSTEMS:
        items = []
        for sys in values(key):
            held = [raw[s][sys] for s in data.SEEDS]
            p = np.array([x["extra"]["prob"] for x in held])
            chosen = np.array([x["pred"] for x in held])
            assert p.shape == (*y.shape, 4) and np.isfinite(p).all() and p.min() >= 0
            np.testing.assert_allclose(p.sum(-1), 1.0, atol=1.0e-7)
            assert np.array_equal(chosen, p.argmax(-1))
            force = (chosen == y).astype(np.int32)
            probs = np.sort(p, axis=-1)
            confidence = probs[..., -1] - (probs[..., -2] if mode == "margin" else 0.0)
            items.append((confidence.transpose(0, 2, 1).reshape(-1, N), force.transpose(0, 2, 1).reshape(-1, N)))
        rs[key] = tuple(np.concatenate(a) for a in zip(*items, strict=True))
    return rs


def estimate(items, weights, targets):
    result = {}
    for name, (scores, hits) in items.items():
        assert hits.shape[1] == N
        curve = np.zeros((len(weights), len(targets) + 1))
        for c, h in zip(scores, hits, strict=True):
            curve += cut(weights, c, h, targets)
        curve /= len(hits)
        baseline = weights @ hits.mean(0) / N
        np.testing.assert_allclose(curve[:, -2], baseline, rtol=1.0e-10, atol=1.0e-10)
        result[name] = curve
    return result


def center(items):
    q = estimate(items, np.ones((1, N), dtype=np.int32), range(1, N + 1))
    for v in q.values():
        np.testing.assert_allclose(v[0, :-1].mean(), v[0, -1], atol=1.0e-12)
    return {k: v[0].tolist() for k, v in q.items()}


def comparisons(est):
    return np.stack([est[m] - est[b] for m, b in CONTROLS], axis=-2)


def resample(raw, central):
    g = np.random.default_rng(RNG)
    select = np.array([k - 1 for k in CHECK] + [N])
    means = {k: np.asarray(v)[select] for k, v in central.items()}
    weights = g.multinomial(N, np.ones(N) / N, size=DRAWS).astype(np.int32)
    sampled = []
    for j in range(0, len(weights), 500):
        z = estimate(raw, weights[j : j + 500], CHECK)
        sampled.append(comparisons(z))
        print("Bootstrap", j + len(sampled[-1]), flush=True)
    deltas = np.concatenate(sampled, axis=0)
    assert deltas.shape == (DRAWS, len(CONTROLS), len(COLS))
    x = comparisons(means)
    s = deltas.std(0, ddof=1)
    ok = s > 1.0e-12
    centered = (deltas[:, ok] - x[ok]) / s[ok]
    cutoff = float(np.quantile(np.abs(centered).max(1), 0.95, method="higher"))
    rows = []
    for i, (m, c) in enumerate(CONTROLS):
        for j, label in enumerate(COLS):
            band = [float(x[i, j] + sign * cutoff * s[i, j]) for sign in (-1, 1)] if ok[i, j] else None
            rows.append(
                dict(
                    a=m,
                    b=c,
                    coverage=label,
                    estimate=float(x[i, j]),
                    si=band,
                    lower_upper=np.quantile(deltas[:, i, j], [0.025, 0.975]).tolist(),
                )
            )
    return dict(cutoff=cutoff, values=rows)


def run():
    key = register()
    grid = {m: ready(m) for m in RANK}
    info = {k: center(v) for k, v in grid.items()}
    for name in SYSTEMS:
        assert (
            info["margin"][name][-2] == info["max"][name][-2]
            or abs(info["margin"][name][-2] - info["max"][name][-2]) < 1.0e-12
        )
        print(name, [round(100 * info["margin"][name][i - 1], 2) for i in CHECK], flush=True)
    result = resample(grid["margin"], info["margin"])
    doc = dict(plan=key, score=info, intervals=result)
    commit(BASE / "curves.json", doc)
    print(hashof(doc))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("command", choices=("test", "register", "verify", "run"))
    a = p.parse_args()
    if a.command == "test":
        test()
    elif a.command == "run":
        run()
    else:
        print(register(a.command == "register"))
