"""Independent participants. Commit reduced answers before generating any target."""

import time
import zlib
from argparse import ArgumentParser
from base64 import b64decode, b64encode
from functools import lru_cache

import numpy as np

from . import plan_counts as fit
from . import plan_graph as graph
from . import title_swap as old
from .freeze import commit, hashof, load

BATCHES = 120
N = 120
SIZE = BATCHES * N
ROOT = fit.HERE / "predictions"
HOLD = 820_000
sim = old.sim
d = old.d


def person_seed(b):
    assert 0 <= b < BATCHES
    return 363_300_000 + 100 * b


def use_model(b):
    assert 0 <= b < BATCHES
    return d.SEEDS[b % len(d.SEEDS)]


@lru_cache(None)
def reserved():
    used = set(sim.inventory(d.resources()))
    ids = d.resources().ids["test"]
    for key, n, times, pairs in (
        (old.old.cohort_key, old.old.BATCHES, 2, old.old.stream_map()[0]),
        (old.seed, old.BATCHES, 1, old.streams()),
    ):
        used.update(key(b) + j for b in range(n) for j in range(100))
        for idx, (e, k) in enumerate(pairs):
            pid = ids[(idx // times) % N]
            used.add(sim.effective(e, pid)[0])
            used.update(sim.effective(k, pid)[1:])
    return frozenset(used)


@lru_cache(None)
def streams():
    ids = d.resources().ids["test"]
    used = set(reserved())
    requested = {person_seed(b) + i for b in range(BATCHES) for i in range(100)}
    assert not (requested & used) and len(requested) == 100 * BATCHES
    used.update(requested)
    start = len(used)
    rows = []
    for i in range(SIZE):
        pid = ids[i % N]
        event = 512_100_000 + i
        while event in used:
            event += SIZE
        used.add(event)
        original = event - sim._stable_seed_offset(pid)
        assert sim.effective(original, pid)[0] == event
        report = 910_200_000 + i
        while True:
            pool = set(sim.effective(report, pid)[1:])
            if len(pool) == 4 and not pool & used:
                break
            report += SIZE
        used.update(pool)
        rows.append((original, report))
    assert len(used) == start + SIZE * 5
    return tuple(rows)


def generate(b, score=False):
    if score:
        from .plan_registry import sealed

        sealed()
    else:
        from .plan_registry import verify

        verify()
    cast, test, attempt = sim.generate_personas(seed=person_seed(b), per_difficulty=160)
    assert test["passed"] and 1 <= attempt <= 100
    ids = d.resources().ids["test"]
    index = {r["id"]: r for r in cast}
    levels = [index[k]["difficulty_type"] for k in ids]
    assert len(cast) == 480 and len(ids) == N and sorted(levels.count(x) for x in set(levels)) == [40] * 3
    records = []
    docs = []
    targets = []
    for i, pid in enumerate(ids):
        slot = b * N + i
        p = index[pid]
        days, src = old.old.one(p, *streams()[slot])
        page = sim.parser.scrub(sim.render_full_memory(src))
        docs.append(dict(event=hashof(days), public=hashof(page)))
        records.append(page)
        if score:
            changed, versions, shift = old.change(src, HOLD + slot)
            assert versions[0][0] == page
            labels = np.array([old.old.target(p, days, view) for view in (src, changed)])
            assert np.all(labels[0] == labels[1]) or shift
            assert set(np.flatnonzero(labels[0] != labels[1])) <= set(fit.prior.J)
            happened = tuple(bool(z["social"]["activities"]) for z in days)
            targets.append((happened, versions[1][0], labels[:, fit.prior.J]))
    order = np.random.default_rng(37_152_000 + b).permutation(N)
    manifest = dict(batch=b, cast=hashof(cast), checks=hashof(docs), order=hashof(order.tolist()), attempt=attempt)
    inputs = [records[i] for i in order]
    if score:
        return manifest, inputs, [targets[i] for i in order]
    assert not targets
    return manifest, inputs


def pack(arr):
    assert arr.dtype == np.uint8 and arr.min() >= 0 and arr.max() < 4
    return b64encode(zlib.compress(arr.tobytes(), 6)).decode("ascii")


def unpack(value, n):
    x = np.frombuffer(zlib.decompress(b64decode(value, validate=True)), dtype=np.uint8)
    assert x.max() < 4
    return x.reshape(len(fit.VIEWS), len(graph.NAMES), n, 2)


def forecast(text, model, check=False):
    array = []
    fingerprints = []
    signals = []
    for view in fit.VIEWS:
        d1 = fit.observe(text, view)
        g, i = graph.identify(d1)
        answers, audit = graph.infer(d1.summary, d1.planned[:16], g, model[view], verify=check)
        values = np.array([answers[k] for k in graph.NAMES])
        assert values.shape == (len(graph.NAMES), g.n, 2)
        assert values.min() >= 0 and values.max() <= 3
        signals.append(audit)
        fingerprints.append(hashof([vars(d1.summary), d1.planned]))
        array.append(values)
        if view == fit.VIEWS[0]:
            original = (g.n, i, g.edges)
        assert original == (g.n, i, g.edges)
    matrix = np.array(array, dtype=np.uint8)
    raw = pack(matrix)
    if check:
        assert np.array_equal(unpack(raw, g.n), matrix)
    return dict(n=g.n, original=i, edges=g.edges, profiles=fingerprints, table=raw, diagnosis=signals)


def record(b, tag):
    z = load(ROOT / f"{b:03d}.json")
    assert z["study"] == tag and z["batch"] == b and z["used"] == use_model(b)
    assert len(z["series"]) == N and z["facts"]["batch"] == b
    return z


def predict(b):
    from . import plan_registry as registry

    stamp = registry.verify()
    recipe = registry.model(use_model(b))
    t = time.monotonic()
    if not (ROOT / f"{b:03d}.json").exists():
        manifest, inputs = generate(b)
        rows = [forecast(x, recipe) for x in inputs]
        doc = dict(batch=b, used=use_model(b), facts=manifest, study=stamp, series=rows)
        commit(ROOT / f"{b:03d}.json", doc)
    check = record(b, stamp)
    print("predictions", b, round(time.monotonic() - t, 3), hashof(check), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("streams", "run"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.action == "streams":
        print("Previous", len(reserved()), "New", len(streams()), hashof(streams()))
    else:
        assert 0 <= args.start < args.stride <= 20
        for b in range(args.start, BATCHES, args.stride):
            predict(b)
