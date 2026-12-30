"""Mirror a single swap of a plan between two dates for one fictitious person.

In both accounts the observed history is independently readable. The query
and all activities are held fixed. Only the intent changes. The benchmark's
published ground truth procedure is rerun on each version after sealing.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np

from . import month_cohort as old
from . import multi_source as d
from . import title_count as title
from .freeze import hashof

BATCHES = 96
N = 120
FIRST = 410_000_000
CASES = N * BATCHES
sim = old.sim


def seed(b):
    assert 0 <= b < BATCHES
    return 230_020_000 + b * 100


@lru_cache(None)
def streams():
    previous = set(sim.inventory(d.resources()))
    previous.update(old.cohort_key(b) + j for b in range(old.BATCHES) for j in range(100))
    ids = d.resources().ids["test"]
    for slot, (offset, report) in enumerate(old.stream_map()[0]):
        pid = ids[(slot // 2) % N]
        previous.add(sim.effective(offset, pid)[0])
        previous.update(sim.effective(report, pid)[1:])
    reserved = set(range(FIRST, FIRST + CASES))
    reserved.update(seed(b) + j for b in range(BATCHES) for j in range(100))
    assert len(reserved) == CASES + BATCHES * 100 and not reserved & previous
    used = previous | reserved
    work = []
    for i in range(CASES):
        pid = ids[i % N]
        e = FIRST + i - sim._stable_seed_offset(pid)
        assert sim.effective(e, pid)[0] == FIRST + i
        k = 730_000_000 + i
        while True:
            z = set(sim.effective(k, pid)[1:])
            if len(z) == 4 and not z & used:
                break
            k += CASES
        used.update(z)
        work.append((e, k))
    assert len(used) == len(previous) + len(reserved) + 4 * CASES
    return tuple(work)


def change(data, index):
    planner = data["planner"]
    assert len(planner) == 30
    assert sorted({p["day_index"] for p in planner}) == [p["day_index"] for p in planner]
    public = old.prompt(data)
    parsed = title.parse(public[0])
    intent = parsed.planned
    assert tuple(bool(v["social_target"]["intent"]) for v in planner) == intent
    days = sorted(sim.parser.dates(sim.parser.sections(public[0])[sim.parser.HEADINGS[1]]))
    group = [(i >= 23, days[i].weekday() >= 5) for i in range(30)]
    pairs = [(i, j) for i, j in combinations(range(16, 30), 2) if group[i] == group[j] and intent[i] != intent[j]]
    if not pairs:
        return data, (public, public), None
    # The selection sees the pattern of plans only. No report, activity,
    # vote, respondent regime, target label or reader output enters it.
    i, j = pairs[int(np.random.default_rng(6_000_000 + index).integers(len(pairs)))]
    copies = list(planner)
    for a, t in ((i, j), (j, i)):
        copies[a] = {**planner[a], "social_target": {**planner[a]["social_target"], "intent": intent[t]}}
    new = {**data, "planner": copies}
    form = old.prompt(new)
    altered = title.parse(form[0])
    assert parsed.reports == altered.reports and parsed.agenda == altered.agenda
    assert np.flatnonzero(np.array(intent) != altered.planned).tolist() == [i, j]
    before, after = public[0].splitlines(), form[0].splitlines()
    assert len(before) == len(after) and Counter(before) == Counter(after)
    diff = [a for a, b in zip(before, after, strict=True) if a != b]
    assert len(diff) == 2 and set(diff) == {"- No social activity planned.", "- Social activity planned."}
    return new, (public, form), (i, j)


def batch(b, score=False):
    if score:
        from .title_plan import sealed

        sealed()
    people, check, attempt = sim.generate_personas(seed=seed(b), per_difficulty=160)
    assert check["passed"] and 1 <= attempt <= 100
    registry = {p["id"]: p for p in people}
    ids = d.resources().ids["test"]
    balance = Counter(registry[k]["difficulty_type"] for k in ids)
    assert len(ids) == N and sorted(balance.values()) == [40, 40, 40]
    draws = streams()
    rows = []
    targets = []
    witnesses = []
    for j, pid in enumerate(ids):
        p = registry[pid]
        slot = b * N + j
        events, sources = old.one(p, *draws[slot])
        altered, pair, shift = change(sources, slot)
        rows.extend(pair)
        exact = pair[0][1] == pair[1][1]
        witnesses.append(dict(events=hashof(events), swap=shift, same_grid=exact))
        if score:
            y, z = [old.target(p, events, c) for c in (sources, altered)]
            assert all(y[k] == z[k] for k in range(d.NQ) if k not in title.J)
            if not shift:
                assert y == z
            targets.append([y, z])
    perm = np.random.default_rng(54_100 + b).permutation(len(rows))
    data = [rows[k] for k in perm]
    inverse = np.argsort(perm)
    assert [data[x] for x in inverse] == rows
    notes = dict(
        batch=b,
        profiles=hashof(people),
        attempt=attempt,
        seeds=hashof(draws),
        checks=witnesses,
        texts=hashof([row[0] for row in data]),
        grids=hashof([row[1] for row in data]),
        order=hashof(perm.tolist()),
    )
    if score:
        return data, notes, inverse, np.array(targets, int)
    assert not targets
    return data, notes
