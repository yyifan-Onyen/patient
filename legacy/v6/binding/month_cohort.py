"""Two possible months for one synthetic person, each reported twice.

Use only the reproducibly verified upstream population, event, reporting
and rendering functions. The benchmark's numeric seeds are replaced.
Every input in a batch is deidentified and presented in random order.
No labels are generated during prediction.
"""

from collections import Counter
from functools import lru_cache

import numpy as np

from . import multi_overlap as sim
from . import multi_source as d
from .freeze import hashof

BATCHES = 64
N = 120
DIMS = (N, 2, 2, d.NQ)
FIRST = 300_000_000
SLOTS = BATCHES * N * 2


def cohort_key(b):
    assert 0 <= b < BATCHES
    return 100_000_000 + b * 100


def fit(b):
    return d.SEEDS[b % len(d.SEEDS)]


@lru_cache(1)
def stream_map():
    """Effective stream identifiers. A noise stream is shared only within a paired comparison."""
    a = d.resources()
    previous = set(sim.inventory(a))
    reserved = {cohort_key(b) + r for b in range(BATCHES) for r in range(100)}
    reserved.update(range(FIRST, FIRST + SLOTS))
    assert not previous & reserved and len(reserved) == BATCHES * 100 + SLOTS
    used = previous | reserved
    names = a.ids["test"]
    assert len(names) == N
    pairs = []
    skips = 0
    for slot in range(SLOTS):
        pid = names[(slot // 2) % N]
        e = FIRST + slot
        base = e - sim._stable_seed_offset(pid)
        assert sim.effective(base, pid)[0] == e
        key = 800_000_000 + slot
        while True:
            public = set(sim.effective(key, pid)[1:])
            if not used & public and len(public) == len(sim.MODES):
                break
            key += SLOTS
            skips += 1
        used.update(public)
        pairs.append((base, key))
    assert len(used) == len(previous) + len(reserved) + SLOTS * 4
    return tuple(pairs), skips


def one(p, seed, report):
    events = sim.generate_event_table(p, start_date=sim.START_DATE, num_days=sim.NUM_DAYS, base_seed=seed)
    _, sources = sim.public_sources(p, events, report)
    return events, sources


def prompt(sources):
    text = sim.parser.scrub(sim.render_full_memory(sources))
    grid = d.compute_all_mu(sources)
    return text, grid


def target(p, events, sources):
    # The reference consumes real channel observations for some questions.
    # Always recompute labels for each projection. Do not presume stability.
    g = sim.compute_all_ground_truths(events, p, sources)
    return [d.SPACES[i].index(g[q]["answer"]) for i, q in enumerate(d.QUESTIONS)]


def generated(b, score=False):
    people, check, attempt = sim.generate_personas(seed=cohort_key(b), per_difficulty=160)
    assert check["passed"] and 1 <= attempt <= 100 and len(people) == 480
    by_id = {p["id"]: p for p in people}
    test = d.resources().ids["test"]
    assert set(by_id) == set(d.resources().map)
    balance = Counter(by_id[p]["difficulty_type"] for p in test)
    assert len(balance) == 3 and set(balance.values()) == {40}
    pairs, skips = stream_map()
    forms = []
    results = []
    traces = []
    for i, pid in enumerate(test):
        p = by_id[pid]
        f = (b * N + i) * 2
        block = pairs[f : f + 2]
        e0 = []
        for e, _ in block:
            observed = []
            for _, k in block:
                w, x = one(p, e, k)
                observed.append(hashof(w))
                forms.append(prompt(x))
                if score:
                    results.append(target(p, w, x))
            assert observed[0] == observed[1]
            e0.append(observed[0])
        # Distinct random streams need not in general imply different events.
        traces.append(e0)
    assert len(forms) == 4 * N and len(traces) == N
    perm = np.random.default_rng(90_000 + b).permutation(len(forms))
    inv = np.argsort(perm)
    data = [forms[i] for i in perm]
    assert [data[j] for j in inv] == forms
    notes = dict(
        batch=b,
        fit=fit(b),
        people=hashof(people),
        attempt=attempt,
        events=traces,
        skips=skips,
        slots=hashof(pairs),
        text=hashof([row[0] for row in data]),
        votes=hashof([row[1] for row in data]),
        order=hashof(perm.tolist()),
    )
    if score:
        assert len(results) == 4 * N
        return data, notes, inv, np.asarray(results, np.int16).reshape(DIMS)
    assert not results
    return data, notes


def check_original():
    a = d.resources()
    pairs, skips = stream_map()
    print("Effective streams", len(pairs), "source retries", skips)
    for s in d.SEEDS:
        people, root = sim.profile_map(a, s)
        assert root == int(s[1:])
        notes = {p["id"]: p for p in people}
        for pid in a.ids["dev"]:
            p = notes[pid]
            events, sources = one(p, root, root)
            text, votes = prompt(sources)
            assert text == sim.md.visible(a, s, pid) and votes == a.direct(s, pid)
            assert tuple(target(p, events, sources)) == a.label(s, pid)
        print(
            s,
            "old dev matched",
            len(a.ids["dev"]),
            Counter(notes[p]["difficulty_type"] for p in a.ids["test"]),
            flush=True,
        )


if __name__ == "__main__":
    check_original()
