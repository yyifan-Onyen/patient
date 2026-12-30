"""Audit the selective summary without touching any answer or threshold.

All alternative reductions are post hoc and descriptive. The paper keeps
the released benchmark's macro formula and the registered forced decisions.
"""

import csv
import io
from argparse import ArgumentParser
from fractions import Fraction
from itertools import product

import numpy as np

from . import multi_report as source
from .assessment import identity
from .freeze import commit, hashof

ROOT = source.OUT / "coverage"
COUNT = 20000
SEED = 611430
SYSTEMS = ("linked", "totals", "answer-grid-direct", "DSNBF-direct", "answer-grid-extracted", "DSNBF-extracted")
PAIRS = (("linked", "totals"), ("answer-grid-direct", "DSNBF-direct"), ("answer-grid-extracted", "DSNBF-extracted"))
DISPLAY = ("published", "aggregated", "adjusted")


def reduce(n, a, h, f):
    """a,h,f are counts of answers, kept hits, original hits by question."""
    n = np.asarray(n, float)
    a, h, f = [np.asarray(x, float) for x in (a, h, f)]
    assert np.all((h >= 0) & (a >= h) & (f >= h) & (a <= n) & (n >= f) & (n - a >= f - h))
    assert np.all(a.sum(-1) > 0) and np.all(f.sum(-1) > 0)
    c = a / n
    q = np.divide(h, a, out=np.zeros_like(h), where=a > 0)
    p = q.sum(-1) / (a > 0).sum(-1)
    q = np.where(a > 0, q, p[..., None])
    cov = (c * (q - p[..., None])).mean(-1)
    coverage = c.mean(-1)
    forced = f.mean(-1) / n
    total = h.sum(-1)
    pooled = total / a.sum(-1)
    retained = total / f.sum(-1)
    proxy = p * coverage / forced
    published = 1.25 * p * coverage / (0.25 * forced + coverage)
    counted = 1.25 * total / (0.25 * f.sum(-1) + a.sum(-1))
    adjusted = np.divide(1.25 * p * retained, 0.25 * p + retained, out=np.zeros_like(p), where=retained > 0)
    np.testing.assert_allclose(pooled, p + cov / coverage, atol=1e-13)
    np.testing.assert_allclose(retained, proxy + cov / forced, atol=1e-13)
    np.testing.assert_allclose(counted, published + 1.25 * cov / (0.25 * forced + coverage), atol=1e-13)
    assert np.all((counted <= 1 + 1e-12) & (adjusted <= 1 + 1e-12))
    return dict(
        retained=retained,
        proxy=proxy,
        reported_difference=proxy - retained,
        published=published,
        aggregated=counted,
        adjusted=adjusted,
        coverage=coverage,
        forced=forced,
        precision=p,
        pooled=pooled,
        covariance=cov,
    )


def ceiling(n, q):
    """Tight maximum for n trials each, any positive number of answered types.

    At fixed counts, remove hits on refusals. The remaining ratio of affine
    forms attains a maximum at a vertex of the per-type accuracy cube.
    Hold the number of all-wrong types fixed. Their combined share of accepted
    answers is maximized by n responses per wrong type, one per right type.
    """
    assert n > 0 and q > 0
    return max(
        (5 * Fraction(k - m, k) / (5 - Fraction(n * m, n * m + k - m)), k, m) for k in range(1, q + 1) for m in range(k)
    )


def enumerate_counts(n, q):
    # For every possible number of responses and hits in every question,
    # declining a correct answer can only increase the denominator.
    modes = [(a, h, Fraction(h, a) if a else Fraction(0)) for a in range(n + 1) for h in range(a + 1)]
    best = Fraction()
    for cases in product(modes, repeat=q):
        h = sum(v[1] for v in cases)
        if h:
            a = sum(v[0] for v in cases)
            p = sum(v[2] for v in cases) / sum(int(v[0] > 0) for v in cases)
            best = max(best, 5 * p * a / (h + 4 * a))
    return best


def test():
    # With two people and two questions, exhaust all answer/correctness patterns.
    mask = np.array(list(product((False, True), repeat=4))).reshape(-1, 2, 2)[1:]
    keep = np.repeat(mask, len(mask), axis=0)
    full = np.tile(mask, (len(mask), 1, 1))
    v = reduce(2, keep.sum(1), (keep & full).sum(1), full.sum(1))
    for j, (a, z) in enumerate(zip(keep, full, strict=True)):
        hits = (a & z).sum()
        recall = Fraction(int(hits), int(z.sum()))
        perf = [Fraction(int(col[ask].sum()), int(ask.sum())) for col, ask in zip(z.T, a.T, strict=True) if ask.any()]
        p = sum(perf) / len(perf)
        expected = source.reference.metrics.f_beta_selective_macro(float(p), a.mean(), z.mean(), beta=0.5)
        np.testing.assert_allclose(expected, v["published"][j], atol=1e-12)
        assert abs(float(recall) - v["retained"][j]) < 1.0e-12
        if a.sum(0)[0] == a.sum(0)[1]:
            assert abs(v["published"][j] - v["aggregated"][j]) < 1.0e-12
    # No dropped question. Relative weight of errors varies by question.
    audit = reduce(10, [10, 1], [10, 0], [10, 0])
    assert audit["retained"] == 1 and abs(audit["proxy"] - 0.55) < 1e-12
    for n, q in ((1, 4), (2, 5), (3, 4), (5, 3), (8, 2)):
        assert enumerate_counts(n, q) == ceiling(n, q)[0]
    best = ceiling(120, 18)
    assert best == (Fraction(2329, 2034), 18, 1)
    # Sharp maximum using unequal positive coverage on all 18 questions.
    example = reduce(120, [120] + [1] * 17, [0] + [1] * 17, [0] + [1] * 17)
    assert example["published"] > 1 and example["retained"] == 1 and example["aggregated"] < 1
    oracle = source.reference.metrics.f_beta_selective_macro(17 / 18, 137 / 2160, 17 / 2160, beta=0.5)
    np.testing.assert_allclose(oracle, example["published"])
    truth = np.zeros((120, 18), dtype=int)
    pred = np.ones_like(truth)
    pred[0, 1:] = 0
    keep = np.zeros_like(truth, dtype=bool)
    keep[:, 0] = True
    keep[0, :] = True
    official = source.score(pred, keep, truth)
    assert abs(official["f05"] - float(best[0])) < 1e-12
    print("Artificial maximum", best, float(oracle))
    print("Exhaustive patterns", len(v["published"]), "min", v["published"].min(), "max", v["published"].max())


def gather():
    saved = source.receipts()
    labels = source.targets()
    m = source.d
    raw = {}
    meta = {}
    check = 0
    for s, y in zip(m.SEEDS, labels, strict=True):
        for name, entry in saved[s].items():
            pred = np.array(entry["pred"])
            mask = np.array(entry["keep"])
            hit = pred == y
            assert pred.shape == hit.shape == mask.shape == (120, 18)
            cases = np.stack([mask, mask & hit, hit], axis=0)
            row = reduce(120, *cases.sum(1))
            metrics = source.score(pred, mask, y)
            for k, j in (
                ("coverage", "coverage"),
                ("precision", "selective"),
                ("pooled", "micro"),
                ("published", "f05"),
                ("forced", "forced"),
            ):
                np.testing.assert_allclose(row[k], metrics[j], atol=1e-12)
            check += 1
            record = {k: float(v) for k, v in row.items()}
            record.update(
                people=120,
                questions=18,
                unanswered=int((~mask.any(0)).sum()),
                responses=int(mask.sum()),
                hits=int((hit & mask).sum()),
                all_hits=int(hit.sum()),
            )
            meta.setdefault(name, {})[s] = record
            if name in SYSTEMS:
                raw.setdefault(name, []).append(cases)
    assert len(raw) == 6
    cube = np.array([raw[name] for name in SYSTEMS], float)
    assert cube.shape == (6, 4, 3, 120, 18)
    print("Official comparisons", check, "release files")
    return meta, cube


def samples(cube, w):
    n, wid = w.shape
    counts = (w @ cube.transpose(3, 0, 1, 2, 4).reshape(wid, -1)).reshape(n, 6, 4, 3, 18)
    r = reduce(wid, *np.moveaxis(counts, -2, 0))
    out = {}
    for i, k in enumerate(SYSTEMS):
        out[k + "-proxy-minus-retained"] = r["reported_difference"][:, i].mean(-1)
        out[k + "-published-minus-counted"] = (r["published"][:, i] - r["aggregated"][:, i]).mean(-1)
    for u, v in PAIRS:
        i, j = SYSTEMS.index(u), SYSTEMS.index(v)
        for key in DISPLAY:
            out[key + "-" + u + "-vs-" + v] = (r[key][:, i] - r[key][:, j]).mean(-1)
    assert len(out) == 21
    return tuple(out), np.stack(list(out.values()), axis=-1) * 100


def run():
    meta, cube = gather()
    keys, points = samples(cube, np.ones((1, 120)))
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(COUNT // 200):
        w = rng.multinomial(120, np.full(120, 1 / 120), size=200)
        labels, x = samples(cube, w)
        assert labels == keys
        values.append(x)
    matrix = np.concatenate(values)
    assert matrix.shape == (COUNT, len(keys)) and np.isfinite(matrix).all()
    std = matrix.std(0, ddof=1)
    assert std.min() > 1.0e-9
    quantile = float(np.quantile(abs((matrix - points) / std).max(-1), 0.95, method="higher"))
    delta = quantile * std
    intervals = {k: [float(u), float(u - v), float(u + v)] for k, u, v in zip(keys, points[0], delta, strict=True)}
    for k in SYSTEMS:
        rows = list(meta[k].values())
        print(k, *[f"{100 * np.mean([r[z] for r in rows]):.3f}" for z in ("proxy", "retained", *DISPLAY)])
    for k, v in intervals.items():
        print(k, *[f"{x:.3f}" for x in v])
    result = dict(
        identity=identity(__file__),
        prior=source.plan.verify(),
        metrics=meta,
        method=(
            "After examining original outcomes, 20000 resamples of 120 shared identifiers "
            "and simultaneous descriptive intervals over 21 contrasts"
        ),
        seed=SEED,
        repeats=COUNT,
        quantile=quantile,
        intervals=intervals,
    )
    digest = hashof(result)
    commit(ROOT / (digest + ".json"), result)
    stream = io.StringIO()
    writer = csv.writer(stream)
    fields = list(next(iter(meta[SYSTEMS[0]].values())))
    writer.writerow(["source", "version", *fields])
    for key in sorted(meta):
        for v, record in meta[key].items():
            writer.writerow([key, v, *[record[t] for t in fields]])
    dest = ROOT / (digest + ".csv")
    if not dest.is_file():
        with dest.open("x", newline="") as handle:
            handle.write(stream.getvalue())
    assert dest.read_bytes() == stream.getvalue().encode()
    print(digest)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("test", "report"))
    args = p.parse_args()
    test()
    if args.mode == "report":
        run()
