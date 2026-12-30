"""Independent simulation for the priced policy. No forecasts read event labels."""

import time
from argparse import ArgumentParser
from functools import lru_cache

import numpy as np

from . import plan_counts as fit
from . import plan_dual as dual
from . import plan_graph as graph
from . import plan_input as earlier
from . import plan_registry as registry
from .freeze import commit, hashof, load

BATCHES = 192
N = earlier.N
SIZE = N * BATCHES
ROOT = fit.HERE / "priced"
RECORDS = ROOT / "decisions"
FLIP = 1_700_000
SHUFFLE = 91_263_000
sim = earlier.sim
data = earlier.d


def use(b):
    assert 0 <= b < BATCHES
    return data.SEEDS[b % 4]


@lru_cache(None)
def streams():
    ids = data.resources().ids["test"]
    used = set(earlier.reserved())
    for b in range(earlier.BATCHES):
        used.update(range(earlier.person_seed(b), earlier.person_seed(b) + 100))
        used.add(37_152_000 + b)
    for i, (e, h) in enumerate(earlier.streams()):
        pid = ids[i % N]
        used.add(sim.effective(e, pid)[0])
        used.update(sim.effective(h, pid)[1:])
        used.add(6_000_000 + earlier.HOLD + i)
    size = len(used)
    for i in range(SIZE):
        used.add(6_000_000 + FLIP + i)
    used.update(range(SHUFFLE, SHUFFLE + BATCHES))
    assert len(used) - size == BATCHES + SIZE
    people = []
    for b in range(BATCHES):
        x = 384_000_000 + 100 * b
        while used.intersection(range(x, x + 100)):
            x += 100 * BATCHES
        used.update(range(x, x + 100))
        people.append(x)
    rows = []
    for i in range(SIZE):
        pid = ids[i % N]
        e = 571_000_000 + i
        while e in used:
            e += SIZE
        used.add(e)
        origin = e - sim._stable_seed_offset(pid)
        assert sim.effective(origin, pid)[0] == e
        h = 977_000_000 + i
        while True:
            pool = set(sim.effective(h, pid)[1:])
            if len(pool) == 4 and not pool & used:
                break
            h += SIZE
        used.update(pool)
        rows.append((origin, h))
    assert len(used) - size == 101 * BATCHES + 6 * SIZE
    return tuple(people), tuple(rows)


def generate(b, score=False):
    from . import dual_lock

    if score:
        dual_lock.sealed()
    else:
        dual_lock.verify()
    headers, seeds = streams()
    cast, tests, attempt = sim.generate_personas(seed=headers[b], per_difficulty=160)
    assert 1 <= attempt <= 100 and tests["passed"]
    roster = {m["id"]: m for m in cast}
    ids = data.resources().ids["test"]
    levels = [roster[pid]["difficulty_type"] for pid in ids]
    assert len(cast) == 480 and len(ids) == 120 and sorted(levels.count(x) for x in set(levels)) == [40, 40, 40]
    people = []
    checks = []
    labels = []
    for j, pid in enumerate(ids):
        i = b * N + j
        person = roster[pid]
        days, src = earlier.old.old.one(person, *seeds[i])
        doc = sim.parser.scrub(sim.render_full_memory(src))
        people.append(doc)
        checks.append((hashof(days), hashof(doc)))
        if score:
            peer, views, flipped = earlier.old.change(src, FLIP + i)
            assert views[0][0] == doc
            truth = np.array([earlier.old.old.target(person, days, k) for k in (src, peer)])
            delta = tuple(np.flatnonzero(truth[0] != truth[1]))
            assert not delta or (flipped and set(delta) <= set(fit.prior.J))
            social = tuple(bool(d["social"]["activities"]) for d in days)
            labels.append((social, views[1][0], truth[:, fit.prior.J]))
    order = np.random.default_rng(SHUFFLE + b).permutation(N)
    info = dict(population=hashof(cast), people=hashof(checks), order=hashof(order.tolist()), attempts=attempt)
    texts = [people[k] for k in order]
    if score:
        return info, texts, [labels[k] for k in order]
    assert not labels
    return info, texts


def forecast(text, params):
    out = []
    log = []
    profiles = []
    fixed = None
    for view in fit.VIEWS:
        d = fit.observe(text, view)
        g, i = graph.identify(d)
        ident = (g.n, g.edges, i)
        if fixed is not None:
            assert fixed == ident
        fixed = ident
        array, audit = dual.infer(d.summary, d.planned[:16], g, params[view])
        assert array.shape == (len(dual.NAMES), g.n, 2)
        out.append(array)
        profiles.append(hashof([vars(d.summary), d.planned]))
        log.append(audit)
    return dict(signature=list(fixed), profiles=profiles, forecast=earlier.pack(np.stack(out)), log=log)


def file(b):
    return RECORDS / f"{b:03d}.json"


def read(b, proof):
    z = load(file(b))
    assert z["design"] == proof and z["batch"] == b and z["fit"] == use(b)
    assert len(z["individual"]) == N
    return z


def run(b):
    from . import dual_lock

    parameters = registry.model(use(b))
    proof = dual_lock.verify()
    tic = time.monotonic()
    if not file(b).exists():
        info, docs = generate(b)
        forecasts = [forecast(s, parameters) for s in docs]
        commit(file(b), dict(batch=b, design=proof, fit=use(b), info=info, individual=forecasts))
    print("Predicted", b, hashof(read(b, proof)), round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("streams", "run"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.action == "streams":
        print(BATCHES, SIZE, len(streams()[1]), hashof(streams()))
    else:
        assert 0 <= args.start < args.stride <= 24
        for b in range(args.start, BATCHES, args.stride):
            run(b)
