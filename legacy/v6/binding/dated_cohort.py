"""A new simulation for a monthly reader. Do not issue population labels until sealing.

Two independent realizations per new person and two reporting seeds per
realization. A reporting seed is shared across months, within person, to
match the design of month_cohort. Disjoint streams across all older cohorts.
"""

from collections import Counter
from functools import lru_cache

import numpy as np

from . import dual_data as last
from . import month_cohort as env
from . import multi_source as data
from .freeze import hashof

sim = env.sim
BATCHES = 128
N = env.N
WAVES = 2
OBS = N * WAVES**2
SLOTS = BATCHES * N * WAVES
OUT = data.RUN / "daily-law"
DAILY = (
    "active",
    "second",
    "voluntary",
    "exercise",
    "deliberate",
    "slept-seven",
    "short",
    "after-midnight",
    "worked",
    "overtime",
    "outside",
)
ORDER = 8706170


def fit(b):
    return data.SEEDS[b % 4]


@lru_cache(1)
def history():
    """Also reserve exchange, ordering and rejection-sampling keys."""
    early = last.earlier
    old = early.old
    used = set(early.reserved())
    used.update(54_100 + b for b in range(old.BATCHES))
    for edition in data.SEEDS:
        used.update(range(int(edition[1:]), int(edition[1:]) + 100))
    ids = data.resources().ids["test"]
    for i in range(old.CASES):
        used.add(6_000_000 + i)
    used.update(90_000 + b for b in range(env.BATCHES))
    for b in range(early.BATCHES):
        used.update(range(early.person_seed(b), early.person_seed(b) + 100))
        used.add(37_152_000 + b)
    for i, (e, h) in enumerate(early.streams()):
        pid = ids[i % N]
        used.add(sim.effective(e, pid)[0])
        used.update(sim.effective(h, pid)[1:])
        used.add(6_000_000 + early.HOLD + i)
    people, streams = last.streams()
    for b, t in enumerate(people):
        used.update(range(t, t + 100))
        used.add(last.SHUFFLE + b)
    for i, (e, h) in enumerate(streams):
        pid = ids[i % N]
        used.add(sim.effective(e, pid)[0])
        used.update(sim.effective(h, pid)[1:])
        used.add(6_000_000 + last.FLIP + i)
    return frozenset(used)


@lru_cache(1)
def streams():
    ids = data.resources().ids["test"]
    used = set(history())
    size = len(used)
    headers = []
    orders = []
    for b in range(BATCHES):
        key = ORDER + b
        while key in used:
            key += BATCHES
        orders.append(key)
        used.add(key)
        head = 626_800_000 + 100 * b
        while used.intersection(range(head, head + 100)):
            head += BATCHES * 100
        used.update(range(head, head + 100))
        headers.append(head)
    pairs = []
    for i in range(SLOTS):
        pid = ids[(i // WAVES) % N]
        event = 645_200_000 + i
        while event in used:
            event += SLOTS
        used.add(event)
        first = event - sim._stable_seed_offset(pid)
        assert sim.effective(first, pid)[0] == event
        key = 1_040_500_000 + i
        while True:
            sr = set(sim.effective(key, pid)[1:])
            if len(sr) == 4 and not used.intersection(sr):
                break
            key += SLOTS
        used.update(sr)
        pairs.append((first, key))
    assert len(used) == size + 101 * BATCHES + 5 * SLOTS
    return tuple(headers), tuple(orders), tuple(pairs)


def raw_labels(days):
    rows = []
    for r in days:
        social = r["social"]
        activity = len(social["activities"])
        workout = r["exercise"]
        sleep = r["sleep"]
        hours = float(sleep["duration_h"])
        hour, minute = (int(v) for v in sleep["bedtime"].split(":"))
        late = hour < 12 and 60 * hour + minute > 0
        work = float(r["work"]["hours"])
        diet = r["diet"]
        current = (
            activity > 0,
            activity >= 2,
            not social["supporting_other"],
            workout["did_exercise"],
            workout["intentional"],
            hours >= 7.0,
            hours < 6.0,
            late,
            work > 0,
            work > 9.0,
            diet["meals"] > diet["home_cooked"],
        )
        rows.append(current)
    z = np.asarray(rows, dtype=bool).T
    assert z.shape == (len(DAILY), 30)
    return z


def release(b, score=False):
    assert -4 <= b < 0
    seed = fit(b)
    a = data.resources()
    ids = a.ids["test"]
    trials = [(sim.md.visible(a, seed, p), a.direct(seed, p)) for p in ids]
    notes = dict(batch=b, seed=seed, people=hashof(ids), observed=hashof(trials))
    if score:
        labels = np.asarray([a.label(seed, k) for k in ids], np.int16)
        return trials, notes, labels
    return trials, notes


def fresh(b, score=False):
    assert 0 <= b < BATCHES
    headers, orders, seeds = streams()
    crowd, quality, tries = sim.generate_personas(seed=headers[b], per_difficulty=160)
    assert len(crowd) == 480 and quality["passed"] and 1 <= tries <= 100
    profiles = {p["id"]: p for p in crowd}
    ids = data.resources().ids["test"]
    balance = Counter(profiles[i]["difficulty_type"] for i in ids)
    assert len(balance) == 3 and set(balance.values()) == {40}
    docs = []
    states = []
    outputs = []
    events = []
    for j, pid in enumerate(ids):
        profile = profiles[pid]
        k = (b * N + j) * WAVES
        pair = seeds[k : k + WAVES]
        for e, _ in pair:
            worlds = []
            for _, h in pair:
                w, visible = env.one(profile, e, h)
                worlds.append(hashof(w))
                docs.append(env.prompt(visible))
                if score:
                    states.append(raw_labels(w))
                    outputs.append(env.target(profile, w, visible))
            assert len(set(worlds)) == 1
            events.append(worlds[0])
    assert len(docs) == OBS
    order = np.random.default_rng(orders[b]).permutation(OBS)
    trial = [docs[i] for i in order]
    notes = dict(
        batch=b,
        seed=fit(b),
        attempt=tries,
        people=hashof(crowd),
        events=hashof(events),
        distinct=len(set(events)),
        order=hashof(order.tolist()),
        observed=hashof(trial),
    )
    if score:
        assert len(outputs) == len(states) == OBS
        y = np.asarray(outputs, np.int16).reshape(N, 2, 2, data.NQ)
        external = np.stack(states)
        assert np.array_equal(external[::2], external[1::2])
        return trial, notes, np.argsort(order), y, external
    assert not states and not outputs
    return trial, notes


def obtain(b, score=False):
    from . import dated_lock as lock

    if score:
        lock.sealed()
    else:
        lock.verify()
    return (fresh if b >= 0 else release)(b, score)


if __name__ == "__main__":
    print("Previous seeds", len(history()), "batches", BATCHES, "stream index", hashof(streams()), flush=True)
