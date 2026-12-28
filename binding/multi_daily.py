"""Prediction over English diaries, keeping marginal and temporal features separate.

A kernel over learned ranks is the probability that two records fall on
the same side of a threshold drawn from the training distribution. Center
and scale all kernel components on training records only.
"""

import argparse
import time
from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from . import multi_diary as parser
from . import multi_events as extract
from . import multi_kernel as learner
from . import multi_source as d

RANKS = ("linear", "stumps", "neighborhood", "mixed")
NAMES = ("marginal", "aligned", "random")
PERMUTE = 1


@lru_cache(None)
def records(s, part):
    assert part in ("train", "dev", "calibration")
    a = d.resources()
    return [visible(a, s, pid) for pid in a.ids[part]]


def visible(a, s, pid):
    ref = "benchmark/seeds/" + s + "/nl_renders/" + pid + ".md"
    return parser.scrub(a.zip.read(a.paths[ref]).decode("utf-8"))


@lru_cache(None)
def cards(s, part):
    return [parser.parse(value) for value in records(s, part)]


def shuffled(rows, ix):
    if not ix:
        return rows
    # The identical random assignment of calendar positions is used in
    # training and inference, regardless of row order or corpus identity.
    return [parser.permute(a, np.random.default_rng(971357 + ix)) for a in rows]


def diary(rows, ix=0):
    return extract.Diary(shuffled(rows, ix))


def tables(train, query, linked=True):
    before, after = [], []
    levels = (0, 1, 2) if linked else (0, 1)
    for q in d.QUESTIONS:
        a = train.matrix(q, levels)
        b = query.matrix(q, levels)
        use = a.std(axis=0) > 1.0e-7
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.any(use)
        before.append(a[:, use])
        after.append(b[:, use])
    return before, after


def ranked(train, test):
    def transform(base, z):
        return (np.searchsorted(base, z, side="left") + np.searchsorted(base, z, side="right")) / (2 * len(base))

    ordered = np.sort(train, axis=0)
    t, r = [np.column_stack([transform(col, z) for col, z in zip(ordered.T, x.T, strict=True)]) for x in (train, test)]
    y = t.std(axis=0) > 1.0e-9
    return t[:, y], r[:, y]


def center(k, r):
    avg = k.mean(axis=1, keepdims=True)
    kk = k - avg - avg.T + avg.mean()
    rr = r - r.mean(axis=1, keepdims=True) - avg.T + avg.mean()
    scale = 5.0 / np.maximum(1.0e-9, np.trace(kk) / len(k))
    return kk * scale, rr * scale


def components(x, u):
    z, w = ranked(x, u)
    mean = x.mean(0)
    scale = x.std(0)
    a, b = [np.clip((v - mean) / scale, -4, 4) for v in (x, u)]
    linear = center(a @ a.T, b @ a.T)
    n = z.shape[1]
    distance = cdist(z, z, "cityblock") / n
    cross = cdist(w, z, "cityblock") / n
    stumps = center(1.0 - distance, 1.0 - cross)
    neighborhood = center(np.exp(-5.0 * distance), np.exp(-5.0 * cross))
    return (
        np.stack([k for k, _ in [linear, stumps, neighborhood]]),
        np.stack([r for _, r in [linear, stumps, neighborhood]]),
    )


def basis(x, u):
    units = [components(a, b) for a, b in zip(x, u, strict=True)]
    return tuple(np.stack(v, axis=1) for v in zip(*units, strict=True))


def combine(g, kind="mixed", context=0.0):
    if kind == "mixed":
        mix = 0.4 * g[0] + 0.4 * g[1] + 0.2 * g[2]
    elif kind == "context":
        mix = 0.7 * g[0] + 0.3 * g[1]
    else:
        mix = g[RANKS.index(kind)]
    return mix + context * g[1].mean(axis=0, keepdims=True) + 1.0


def scores(y, k, a, loss="logit", reg=1.0):
    if loss == "square":
        coeff = learner.kernel_ridge(y, k, reg)
        fun = learner.brier_projection
    else:
        assert loss == "logit"
        coeff = learner.kernel_logit(y, k, reg)
        fun = learner.normalize
    return fun((a @ coeff).transpose(1, 0, 2))


def fit_set(x, y, u, trial=False):
    g, h = basis(x, u)
    out = {}
    for tag, loss, r, c in [
        ("linear", "logit", 1.0, 0.0),
        ("stumps", "logit", 1.0, 0.0),
        ("neighborhood", "logit", 1.0, 0.0),
        ("mixed", "logit", 1.0, 0.0),
        ("mixed", "logit", 0.3, 0.0),
        ("mixed", "logit", 0.3, 0.2),
        ("mixed", "square", 2.0, 0.0),
        ("mixed", "square", 4.0, 0.4),
    ]:
        if not trial and tag != "mixed":
            continue
        key = f"{tag}/{loss}/{r}/{c}"
        out[key] = scores(y, combine(g, tag, c), combine(h, tag, c), loss, r)
    return out


def experiment(seed, name):
    align = name != "marginal"
    ix = PERMUTE if name == "random" else 0
    train = diary(cards(seed, "train"), ix)
    test = diary(cards(seed, "dev"), ix)
    a, b = tables(train, test, align)
    _, y = d.public(seed, "train")
    _, truth = d.public(seed, "dev")
    return fit_set(a, y, b, name == "aligned"), truth


def run(splits, profiles):
    for mode in profiles:
        start = time.monotonic()
        results = []
        labels = []
        for seed in splits:
            out, y = experiment(seed, mode)
            results.append(out)
            labels.append(y)
            print(mode, seed, round(time.monotonic() - start, 2), flush=True)
        truth = np.concatenate(labels)
        for key in results[0]:
            p = np.concatenate([r[key] for r in results])
            pred = p.argmax(-1)
            agree = pred == truth
            loss = ((p - learner.labels(truth)) ** 2).sum(axis=2).mean()
            print(
                mode,
                key,
                round(float(100 * agree.mean()), 2),
                [round(float(100 * h.mean()), 1) for h in np.array_split(agree, len(splits))],
                round(float(loss), 5),
                np.round(100 * agree.mean(axis=0)).astype(int).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", nargs="+", choices=d.SEEDS, default=list(d.SEEDS))
    a.add_argument("--profiles", nargs="+", choices=NAMES, default=list(NAMES))
    args = a.parse_args()
    run(args.seeds, args.profiles)
