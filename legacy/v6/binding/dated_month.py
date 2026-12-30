"""All 18 questions from day probabilities, their context and monthly rules.

The incoming object is a list of scrubbed English records. Programs consume
one person's text at a time, in batches, without IDs or labels. A caller
may ask the fitted reader alone without instantiating any competitor.
"""

import argparse
from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch

from . import dated_control as control
from . import dated_fit as fit
from . import dated_meal as meal
from . import dated_read as rd
from . import dated_sum as sums
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_source as data

PENALTY = 1.0
DIET = 3.0
DEFERRAL = (0.15, 0.01, 0.84, 0.0)
UPDATED = (*meal.TASKS, "B3")
ACTIVE = tuple(s for s in rd.STEPS if s != "Ctrl1")


def inactive(views):
    return views.profile.strict[:, 0] == 0


def weekend(views, worked, prior, hard):
    """The public scrub retains only the sentence about strict boundaries."""
    cal = views.book
    p = np.where(cal.present > 0, np.where(np.isfinite(cal.focus), 0.999, 0.001), worked)
    if hard:
        p = (p >= 0.5).astype(float)
    dist = sums.bernoulli(sums.tensor(p * views.weekend)).numpy()
    days = views.weekend.sum(1)
    assert days.min() > 0
    count = np.arange(dist.shape[1])[None, :]
    matching = (dist * (100 * count <= 15 * days[:, None])).sum(1).clip(0.0, 1.0)
    prob = np.column_stack([matching, 1.0 - matching, np.zeros((len(days), 2))])
    prob[inactive(views)] = prior
    return prob, p


@dataclass
class Reader:
    params: dict
    meals: dict
    missing: list

    def infer(self, notes, info, mode="fitted", diagnostics=False):
        blank = np.broadcast_to(mk.MASK / mk.MASK.sum(1, keepdims=True), (notes.size, data.NQ, mk.KMAX))
        # Fill the other fields only after all the dependent states are read.
        out, trace = fit.apply(notes, self.params, blank, mode, collect=True, steps=ACTIVE)
        rest = meal.predict(info, self.meals, mode)
        prior = DEFERRAL if mode == "offset" else self.missing
        rest["B3"], work = weekend(notes, trace["F3"][0], prior, mode == "daily-mode")
        assert set(rest) == set(UPDATED)
        for task, arr in rest.items():
            out[:, data.QUESTIONS.index(task)] = arr
        model.margin(out)
        if diagnostics:
            return out, trace, work
        return out


def prepare(notes, info, y):
    counts = np.bincount(y[inactive(notes), data.QUESTIONS.index("B3")], minlength=3) + 1
    prior = np.r_[counts / counts.sum(), 0.0]
    local = fit.fit(notes, y, PENALTY, steps=ACTIVE)
    diet = meal.fit(info, y, penalty=DIET)
    return Reader(local, diet, prior.tolist())


def reference(notes, info):
    params = {"parameters": {name: [0.0] * sum(x.shape[-1] for _, x in getattr(notes, name).pilots) for name in ACTIVE}}
    diet = {"coef": [0.0] * info.features.shape[-1]}
    return Reader(params, diet, list(DEFERRAL)).infer(notes, info, "offset", diagnostics=True)


def expanded(pages, notes, info):
    """A vector for each global classifier. Its posterior columns are fixed."""
    rows, old = control.control_set(pages, notes)
    raw, _, work = reference(notes, info)
    prior = torch.softmax(info.base.flatten(2), 2).numpy()
    tilt = np.sqrt((prior[:, :, :, None] * info.features.flatten(2, 3).numpy() ** 2).sum(2))
    for j, q in enumerate(data.QUESTIONS):
        if q not in UPDATED:
            np.testing.assert_allclose(raw[:, j], old[:, j], atol=1.0e-11)
            continue
        # Match near-zero tails before applying logs or empirical-rank kernels.
        # Small roundoff from the Fourier product is otherwise orderable.
        level = np.round(raw[:, j], 10)
        arrs = [rows[j], level, np.log(level + 1.0e-6)]
        if q == "B3":
            features = np.dstack([work, notes.weekend, work * notes.weekend, notes.F3.pilots[0][1]])
            arrs.extend([inactive(notes)[:, None], features.mean(1), features.std(1)])
        else:
            for view in (prior, tilt):
                scope = view if q != "Ctrl1" else view[:, -7:]
                arrs.extend([scope.mean(1), scope.std(1)])
        rows[j] = np.hstack(arrs)
    # The empirical-rank model treats distinct floats as distinct observations.
    # Quantize every global input, including variances, before ranking.
    return [np.round(x, 9) for x in rows], raw


def dev(seed):
    begin = monotonic()
    train, dev = [fit.pages(seed, o) for o in ("train", "dev")]
    a, b = [rd.Notes(x) for x in (train, dev)]
    first, second = meal.factors(a), meal.factors(b)
    target, y = [data.public(seed, o)[1] for o in ("train", "dev")]
    learner = prepare(a, first, target)
    results = {mode: learner.infer(b, second, mode) for mode in fit.OPTIONS}
    for k, v in results.items():
        fit.summary(seed, "extended", k, v, y)
    # Train globally pooled versions using these exact prior probabilities.
    predictor = control.train(train, a, target, supplied=expanded(train, a, first))
    rival = predictor.estimate(dev, b, None, supplied=expanded(dev, b, second))
    np.testing.assert_allclose(rival["offset"], results["offset"], atol=1.0e-13)
    for arm, p in rival.items():
        fit.summary(seed, "global", arm, p, y)
        fit.summary(seed, "average", arm, (p + results["fitted"]) / 2, y)
    print("seconds", round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("job", choices=("dev",))
    cli.add_argument("--seed", required=True, choices=data.SEEDS)
    dev(cli.parse_args().seed)
