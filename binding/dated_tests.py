"""Unit checks that do not open test memories or instantiate the new cohorts."""

import argparse
from itertools import product

import numpy as np
import torch

from . import dated_cohort as e
from . import dated_meal as food
from . import dated_predict as f
from . import dated_score as audit
from . import dated_sum as law
from . import diary_forest
from . import multi_source as d


def membership():
    # A vocabulary permutation into unique neutral strings preserves
    # membership within a record. Check it against the analytical intervention.
    from . import multi_diary as parser

    words = sorted(parser.TERMS, key=len, reverse=True)
    for seed in d.SEEDS:
        headings = f.rd.lexicon(f.daily.records(seed, "train"))
        examples = f.daily.records(seed, "dev")[:4]
        for text in examples:
            record = f.rd.page(text, headings)
            for j, v in enumerate(words):
                text = text.replace(v, "item " + str(j))
            shifted = f.rd.page(text, headings)
            drop = f.stripped(record)
            for display in ("open", "hidden"):
                source = f.rd.Notes([drop], display)
                actual = f.rd.Notes([shifted], display)
                for name in f.rd.STEPS:
                    for x, y in zip(getattr(source, name).pilots, getattr(actual, name).pilots, strict=True):
                        for u, v in zip(x, y, strict=True):
                            np.testing.assert_equal(u, v)
    print("16 neutral rewrites preserve all inputs except the targeted title memberships", flush=True)


def checks():
    # Paired draws, answer scoring, support restrictions and serialization.
    rng = np.random.default_rng(4661)
    truth = np.stack([rng.integers(k, size=e.OBS) for k in d.WIDTHS], 1)
    probabilities = f.mk.normalize(rng.standard_normal((e.OBS, 18, 4)))
    keep = rng.standard_normal((e.OBS, 18)) > 0
    pick, answer, probs = f.arrays(f.calls(probabilities, keep), e.OBS)
    assert np.array_equal(answer, keep)
    np.testing.assert_allclose(probs, probabilities, atol=1.0e-7)
    values = audit.classify(truth, pick, answer, probs)
    official = f.ref.results(pick, answer, truth)
    assert np.isclose(values["published"], official["f05"])
    assert np.isclose(values["forced"], official["forced"])
    # Event-level calibration is counted only at the appropriate times.
    daily = rng.random((e.OBS, len(e.DAILY), 30))
    actual = daily >= 0.5
    days = audit.day_scores(daily, actual, pick == truth)
    assert days.shape == (len(e.DAILY), len(audit.DAILY), 2)
    assert np.array_equal(days[:, 0, 0], days[:, 0, 1])
    assert days[6, 0, 1] == 7 * e.OBS and days[2, 0, 1] == actual[:, 0].sum()
    assert days[4, 0, 1] == actual[:, 3].sum()
    y = truth.reshape(e.N, 2, 2, 18)
    grid = np.zeros((*y.shape, d.NS))
    masks = audit.old.conditions(y, grid)
    hit = pick.reshape(y.shape) == y
    counts = audit.old.counts(y, pick.reshape(y.shape), answer.reshape(y.shape), masks)
    assert tuple(counts[0]) == (int(hit.sum()), hit.size)
    expected = [0, 0]
    for i, j in product(range(e.N), range(18)):
        a, b, c, z = y[i, :, :, j].ravel()
        if a == b and c == z and a != c:
            expected[1] += 1
            expected[0] += int(hit[i, :, :, j].all())
    np.testing.assert_array_equal(counts[1], expected)
    # Exercise aggregation on fabricated weights with known signs.
    foo = np.ones((e.BATCHES, len(f.ARMS), len(audit.INFO), 2))
    foo[:, :, :, 0] = 0.5
    foo[:, 0, :, 0] = 0.625
    foo[:, :, 0, :] *= e.OBS * 18
    frames = [
        dict(
            table={
                k: dict(
                    observations=row[j],
                    hits=[0] * 18,
                    changed=[0] * 18,
                    changed_success=[0] * 18,
                    daily=days,
                    **{v: 0.0 for v in audit.SCORE},
                )
                for j, k in enumerate(f.ARMS)
            }
        )
        for row in foo
    ]
    compiled = audit.pool(frames)
    assert len(compiled["tests"]["comparisons"]) == 28
    assert compiled["tests"]["comparisons"][0]["estimate"] == 0.125
    print("Official F, set counts, eligibility, compression and all comparisons pass", flush=True)


def rank_audit(seed):
    def matrix(pages):
        x = f.rd.Notes(pages)
        return f.full.expanded(pages, x, food.factors(x))[0]

    texts = f.fit.pages(seed, "dev")
    train = matrix(f.fit.pages(seed, "train"))
    batch = matrix(texts)
    singles = [matrix([p]) for p in texts]
    features = 0
    for j, x in enumerate(train):
        use = x.std(0) > 1.0e-7
        u = batch[j][:, use]
        v = np.concatenate([m[j] for m in singles])[:, use]
        np.testing.assert_allclose(u, v, rtol=0, atol=1.0e-7)
        for t, col in enumerate(x[:, use].T):
            base = np.sort(col)
            for side in ("left", "right"):
                np.testing.assert_equal(np.searchsorted(base, u[:, t], side), np.searchsorted(base, v[:, t], side))
        features += u.shape[1]
    print("Checked active columns", features, "across", len(texts), "records", flush=True)


def task(seed):
    rank_audit(seed)
    model = f.Predictor(seed)
    a = d.resources()
    rows = [(f.daily.visible(a, seed, h), a.direct(seed, h)) for h in a.ids["dev"]]
    answers = model.predict(rows)
    y = d.public(seed, "dev")[1]
    order = [3, 1, 24, 12, 16, 33, 3]
    alternate = model.predict([rows[j] for j in order])
    singleton = model.predict([rows[3]])
    for key in f.ARMS:
        x = f.arrays(answers["systems"][key], len(rows))
        z = f.arrays(alternate["systems"][key], len(order))
        u = f.arrays(singleton["systems"][key], 1)
        for v, w, t in zip(x, z, u, strict=True):
            np.testing.assert_allclose(v[order], w, atol=1.0e-6)
            np.testing.assert_allclose(v[[3]], t, atol=1.0e-6)
        print(seed, key, int((x[0] == y).sum()), int(x[1].sum()), flush=True)
    for key in f.LATENT:

        def day(rec, n, label):
            return f.read(rec["day"][label], (n, len(e.DAILY), 30), "<f4")

        matrix = day(answers, len(rows), key)
        np.testing.assert_allclose(matrix[order], day(alternate, len(order), key), atol=1.0e-6)
        np.testing.assert_allclose(matrix[[3]], day(singleton, 1, key), atol=1.0e-6)
    print(seed, "isolated and permuted queries passed", model.meta["fit"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("job", choices=("dev", "test"))
    cli.add_argument("--seed", choices=d.SEEDS)
    args = cli.parse_args()
    if args.job == "test":
        diary_forest.test()
        law.tests()
        food.tests()
        checks()
        membership()
    else:
        assert args.seed
        task(args.seed)
