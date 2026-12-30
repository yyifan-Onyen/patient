"""Infer a dictionary of activities from coarse, monthly answer labels.

This is a dataset diagnostic. The hypothesis that *first* titles have
unambiguous meanings was motivated by inspection of the public generator.
Here neither the list of fabricated titles nor daily event labels are
training data. See docs/experiment/binding/multisource.md for provenance.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import multi_daily as daily
from . import multi_diary as parser
from . import multi_source as d
from .freeze import hashof

FOCUS = ("C2", "F1")
J = tuple(d.QUESTIONS.index(q) for q in FOCUS)
assert tuple(d.SPACES[k] for k in J) == (
    ("below_25_pct", "25_to_50_pct", "above_50_pct", "no_plans"),
    ("0_to_3", "4_to_6", "7_or_more", "no_social_activities"),
)
NONE = "no activities"
READERS = ("First", "Last", "Any", "Calendar lexicon", "Self report", "Calendar", "Visible")


@dataclass(frozen=True)
class Page:
    planned: tuple[bool, ...]
    reports: tuple[tuple[str, ...], ...]
    agenda: tuple[tuple[str, ...], ...]
    available: tuple[bool, ...]

    def __post_init__(self):
        assert {len(e) for e in vars(self).values()} == {30}
        assert all(NONE not in day for day in self.reports)
        assert all(not r or ok for r, ok in zip(self.agenda, self.available, strict=True))


def titles(line):
    values = re.findall(r"^- Social: ([^.]+)\.", line, flags=re.M)
    assert len(values) == 1
    value = values[0]
    return () if value == NONE else tuple(value.split(", "))


def parse(text):
    blocks = parser.sections(text)
    plan, self_report, cal = [parser.dates(blocks[k]) for k in parser.HEADINGS[1:4]]
    days = sorted(plan)
    assert days == sorted(self_report) == sorted(cal)
    intended = tuple(parser.plan(plan[key])["social"] for key in days)
    reports = tuple(titles(self_report[key]) for key in days)
    events = tuple(tuple(s.strip() for s in re.findall(r"social event: ([^;(]+?) \(", cal[key])) for key in days)
    active = tuple("Records unavailable" not in cal[key] for key in days)
    return Page(intended, reports, events, active)


def answer(planned, happened):
    assert len(planned) == len(happened) == 30
    pairs = list(zip(planned, happened, strict=True))
    n = sum(planned[-14:])
    m = sum(u and v for u, v in pairs[-14:])
    j = sum((not u) and v for u, v in pairs)
    a = 3 if n == 0 else int(4 * m >= n) + int(2 * m > n)
    b = 3 if not any(happened) else int(j >= 4) + int(j >= 7)
    return a, b


def constraints(pages, targets):
    vocab = sorted({z[0] for page in pages for z in page.reports if z})
    assert len(vocab) > 1
    names = {v: i for i, v in enumerate(vocab)}
    system = []
    for page, (a, b) in zip(pages, targets, strict=True):
        hits = np.zeros((30, len(vocab)), int)
        for i, tokens in enumerate(page.reports):
            if tokens:
                hits[i, names[tokens[0]]] = 1
        plan = np.array(page.planned, bool)
        scope = plan & (np.arange(30) >= 16)
        total = scope.sum()
        if total:
            lo, hi = ((0, (total - 1) // 4), ((total + 3) // 4, total // 2), (total // 2 + 1, total))[a]
            assert 0 <= lo <= hi <= total
            system.append((hits[scope].sum(0), lo, hi))
        else:
            assert a == 3
        if b == 3:
            system.append((hits.sum(0), 0, 0))
        else:
            system.append((hits.sum(0), 1, 30))
            lo, hi = ((0, 3), (4, 6), (7, 30))[b]
            system.append((hits[~plan].sum(0), lo, hi))
    x, low, high = map(np.asarray, zip(*system, strict=True))
    return vocab, x, low, high


def search(x, lo, hi):
    """Return up to two distinct feasible binary vectors.

    In any partial assignment each row's attainable counts lie between
    the count so far and that count plus its remaining row sum. These
    tests can safely discard branches even when some counts are skipped.
    """
    assert np.all(x >= 0) and np.all(hi >= lo)
    n = x.shape[1]
    order = np.argsort(-x.sum(0), kind="stable")
    remaining = np.cumsum(x[:, order[::-1]], axis=1)[:, ::-1]
    solutions = []
    calls = 0

    def solve(bits, seen):
        nonlocal calls
        calls += 1
        k = len(bits)
        if np.any(seen > hi):
            return
        if k == n:
            if np.all(seen >= lo):
                solutions.append(np.asarray(bits)[np.argsort(order)].tolist())
            return
        if np.any(seen + remaining[:, k] < lo):
            return
        for value in (0, 1):
            solve([*bits, value], seen + value * x[:, order[k]])
            if len(solutions) > 1:
                break

    solve([], np.zeros(len(x), int))
    assert all(((lo <= x @ v) & (x @ v <= hi)).all() for v in solutions)
    return solutions, calls


def read(page, keep, method):
    if method in ("First", "Calendar lexicon", "Last"):
        j = -1 if method == "Last" else 0
        active = [bool(z) and z[j] in keep for z in page.reports]
    elif method == "Any":
        active = [bool(keep.intersection(z)) for z in page.reports]
    elif method == "Self report":
        active = list(map(bool, page.reports))
    elif method == "Calendar":
        active = list(map(bool, page.agenda))
    else:
        assert method == "Visible"
        active = [bool(q if ok else r) for q, r, ok in zip(page.agenda, page.reports, page.available, strict=True)]
    return answer(page.planned, active)


@lru_cache(None)
def learn(seed):
    pages = tuple(parse(t) for t in daily.records(seed, "train"))
    target = d.public(seed, "train")[1][:, J]
    vocab, x, lo, hi = constraints(pages, target)
    solutions, calls = search(x, lo, hi)
    if len(solutions) != 1:
        raise ValueError(f"Ambiguous or inconsistent activity counts for {seed}")
    keep = [a for a, take in zip(vocab, solutions[0], strict=True) if take]
    prior = sorted({u for p in pages for r in p.agenda for u in r})
    assert np.array_equal(target, [read(t, set(keep), "First") for t in pages])
    return dict(
        seed=seed,
        words=vocab,
        mask=solutions[0],
        keep=keep,
        calendar=prior,
        calls=calls,
        train=hashof([vars(p) for p in pages]),
        answers=hashof(target.tolist()),
        constraints=hashof([v.tolist() for v in (x, lo, hi)]),
    )


def predict(seed, texts):
    recipe = learn(seed)
    pages = [parse(s) for s in texts]
    return {
        label: np.array(
            [read(p, set(recipe["calendar" if label == "Calendar lexicon" else "keep"]), label) for p in pages],
            dtype=int,
        )
        for label in READERS
    }


if __name__ == "__main__":
    for s in d.SEEDS:
        c = learn(s)
        print(s, len(c["words"]), len(c["keep"]), len(c["calendar"]), c["calendar"] == c["keep"], c["calls"], hashof(c))
        a = predict(s, daily.records(s, "dev"))
        y = d.public(s, "dev")[1][:, J]
        print("Development, out of", len(y), {k: (u == y).sum(0).tolist() for k, u in a.items()})
