"""Learn uncertain daily activity from two binned monthly answers.

No activity vocabulary, event labels or day-specific plan bits enter the
activity model. An empty self-report is taken as a reliable absence, an
assumption specific to the published simulator. An explicit report of helping
someone, or at least three reported items, pins the indicator to one.
When allowed, a positive calendar entry is reliable. A present calendar
without the activity can be truncated, so its coefficient is fitted.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import multi_diary as text
from . import multi_source as source
from . import title_count as prior
from .freeze import hashof

HERE = source.RUN / "hidden-titles"
VIEWS = ("reports", "calendar")
WINDOW = np.arange(30) >= 16


@dataclass(frozen=True)
class Summary:
    report: tuple[int, ...]
    weekend: tuple[bool, ...]
    calendar: tuple[int, ...]

    def __post_init__(self):
        assert len(self.report) == len(self.weekend) == len(self.calendar) == 30
        assert all(n >= 0 for n in self.report) and set(self.calendar) <= {-1, 0, 1}
        assert all(x != 1 or y > 0 for x, y in zip(self.calendar, self.report, strict=True))


@dataclass(frozen=True)
class Diary:
    summary: Summary
    planned: tuple[bool, ...]

    def __post_init__(self):
        assert len(self.planned) == 30 and set(self.planned) <= {True, False}


def observe(rendered, view):
    assert view in VIEWS
    days = sorted(text.dates(text.sections(rendered)[text.HEADINGS[1]]))
    t = prior.parse(rendered)
    logs = text.dates(text.sections(rendered)[text.HEADINGS[2]])
    assert days == sorted(logs)
    # A three denotes a report that directly implies an event in this simulator.
    report = tuple(
        3 if "Was supporting someone else" in logs[key] else min(len(r), 3)
        for r, key in zip(t.reports, days, strict=True)
    )
    calendar = (-1,) * 30
    if view == "calendar":
        calendar = tuple(int(bool(x)) if a else -1 for a, x in zip(t.available, t.agenda, strict=True))
    s = Summary(report, tuple(d.weekday() >= 5 for d in days), calendar)
    return Diary(s, t.planned)


def design(summary, constant=False):
    r = np.asarray(summary.report)
    base = np.ones(30)
    blank = np.asarray(summary.calendar) == 0
    if constant:
        return np.column_stack([base, blank])
    signal = (r == 3).sum()
    totals = ((r > 0).sum() - 16) / 5
    weekend = np.asarray(summary.weekend)
    # Scale slopes to shrink features in the weakly supervised fit.
    return np.column_stack(
        [base, blank, 0.5 * weekend, 0.5 * (r == 2), 0.30 * base * totals, 0.30 * base * (signal - 3) / 2]
    )


def posterior(summary, params):
    x = design(summary, len(params) == 2)
    r = np.asarray(summary.report)
    visible = np.asarray(summary.calendar)
    p = np.where(r == 3, 1.0, expit(x @ params) * (r > 0))
    return np.where(visible == 1, 1.0, p)


def pmf(prob):
    """Independent daily trials. Rows are documents, columns are days."""
    n, d = prob.shape
    out = np.zeros((n, d + 1))
    out[:, 0] = 1.0
    for i in range(d):
        z = prob[:, i, None] * out[:, : i + 1]
        out[:, : i + 1] -= z
        out[:, 1 : i + 2] += z
    return out


def probability(prob, mask):
    """Probability of an allowed count and exact derivatives for each day."""
    n, d = prob.shape
    assert mask.shape == (n, d + 1)
    forward = np.zeros((d + 1, n, d + 1))
    forward[0, :, 0] = 1.0
    for i in range(d):
        before = forward[i, :, : i + 1]
        moved = prob[:, i, None] * before
        after = forward[i + 1]
        after[:, : i + 1] = before - moved
        after[:, 1 : i + 2] += moved
    adj = mask.astype(float)
    score = (forward[-1] * adj).sum(1)
    derivative = np.zeros_like(prob, dtype=float)
    for i in reversed(range(d)):
        diff = adj[:, 1 : i + 2] - adj[:, : i + 1]
        derivative[:, i] = (forward[i, :, : i + 1] * diff).sum(1)
        adj = adj[:, : i + 1] + prob[:, i, None] * diff
    np.testing.assert_allclose(score, adj[:, 0], atol=1e-13)
    return score, derivative


def bins(m, horizon=30):
    """C2 count class and provisional F1 class, before the no-event exception."""
    k = np.arange(horizon + 1)
    n = np.atleast_1d(m)[:, None]
    planned = np.where(n == 0, 3, (4 * k >= n).astype(int) + (2 * k > n))
    unplanned = np.broadcast_to((k >= 4).astype(int) + (k >= 7), planned.shape)
    return planned, unplanned


def likelihood(p, planned, y):
    """Joint mass for disjoint subtotals. All-empty is special for F1."""
    assert p.shape == planned.shape == (len(y), 30) and y.shape == (len(p), 2)
    subset = planned & WINDOW
    a, b = bins(subset.sum(-1))
    ok1 = a == y[:, :1]
    ok2 = b == y[:, 1:]
    empty = ((y[:, 1] == 3).astype(float) - (y[:, 1] == 0)) * ok1[:, 0]
    u, gu = probability(p * subset, ok1)
    v, gv = probability(p * ~planned, ok2)
    w, gw = probability(p, np.broadcast_to(np.arange(31) == 0, a.shape))
    prob = u * v + w * empty
    grad = gu * subset * v[:, None] + gv * (~planned) * u[:, None] + empty[:, None] * gw
    assert np.all(prob >= -2.0e-14) and np.all(prob <= 1 + 2.0e-14)
    return np.maximum(prob, 0.0), grad


def objective(theta, x, reported, planned, y):
    p = np.where(reported == 3, 1.0, expit(x @ theta) * (reported > 0))
    score, grad = likelihood(p, planned, y)
    eps = 1.0e-12
    loss = -np.log(score + eps).sum() + 0.5 * theta @ theta
    g = -(p * (1 - p) * grad) / (score[:, None] + eps)
    return loss, theta + np.einsum("ij,ijk->k", g, x)


def train(cases, y, constant=False):
    x = np.stack([design(r.summary, constant) for r in cases])
    ok = np.array([r.summary.report for r in cases])
    ok[np.array([r.summary.calendar for r in cases]) == 1] = 3
    plans = np.array([r.planned for r in cases], bool)
    init = np.zeros(x.shape[-1])
    result = minimize(
        objective,
        init,
        args=(x, ok, plans, y),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=400, ftol=1.0e-13, gtol=1.0e-8),
    )
    assert result.success and np.max(abs(result.jac)) < 5.0e-4, (result.message, result.jac)
    fitted = np.stack([posterior(r.summary, result.x) for r in cases])
    values, _ = likelihood(fitted, plans, y)
    assert values.min() > 1.0e-9
    return dict(
        params=result.x.tolist(),
        loss=float(result.fun),
        smallest=float(values.min()),
        max_grad=float(np.max(abs(result.jac))),
        epochs=int(result.nit),
        n=len(y),
    )


@lru_cache(None)
def fit(seed):
    y = source.public(seed, "train")[1][:, prior.J]
    archive = prior.daily.records(seed, "train")
    out = dict(seed=seed, targets=hashof(y.tolist()))
    for view in VIEWS:
        records = [observe(x, view) for x in archive]
        out[view] = dict(
            regular=train(records, y),
            constant=train(records, y, True),
            inputs=hashof([(vars(r.summary), r.planned) for r in records]),
        )
    return out


if __name__ == "__main__":
    for s in source.SEEDS:
        model = fit(s)
        print(s, hashof(model), [model[v]["regular"] for v in VIEWS])
