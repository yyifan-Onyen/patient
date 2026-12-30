"""Post-evaluation check for shared random draws in the released benchmark.

Follow the documented event and report generators. A shared seed can
change error dependence. It does not imply equal documents or labels.
"""

import argparse
from collections import Counter, defaultdict

import numpy as np

from . import multi_daily as md
from . import multi_diary as parser
from . import multi_plan as plan
from . import multi_report as report
from . import multi_source as d
from .assessment import identity
from .freeze import commit, hashof, load

# Import the sandboxed readers only after verifying the upstream archives.
# isort: off
from survey2agent.data_generation.persona_generator import generate_personas
from survey2agent.data_generation.source_projector import project_all_sources, _stable_seed
from survey2agent.data_generation.event_generator import generate_event_table, _stable_seed_offset
from survey2agent.data_generation.ground_truth import compute_all_ground_truths
from survey2agent.data_generation.constants import START_DATE, NUM_DAYS
from survey2agent.data_generation.nl_render.nl_memory_renderer import render_full_memory

# isort: on
OUT = d.RUN / "stream-replay-v2"
MODES = ("planner", "daily_self_report", "objective_log", "device_log")


def effective(key, pid):
    events = key + _stable_seed_offset(pid)
    reports = tuple(_stable_seed(key, pid, m) for m in MODES)
    return (events, *reports)


def public_sources(p, w, t):
    f = project_all_sources(p, w, base_seed=t)
    z = {s: f[s] if s == "profile_ltm" else f[s]["records"] for s in d.SOURCES}
    return f, z


def profile_map(a, s):
    original = a.read(f"benchmark/seeds/{s}/config/personas.json")
    meta = original["benchmark_metadata"]
    assert meta["seed"] == int(s[1:]) and meta["per_difficulty"] == 160
    return original["personas"], int(s[1:]) + meta["generation_attempt"] - 1


def replay(s):
    a = d.resources()
    people, root = profile_map(a, s)
    t = int(s[1:])
    fresh, check, attempt = generate_personas(seed=t, per_difficulty=160)
    assert check["passed"] and root == t + attempt - 1
    assert [x["id"] for x in people] == [x["id"] for x in fresh]
    mismatch = Counter(p["difficulty_type"] for p, q in zip(people, fresh, strict=True) if p != q)
    print(s, "Changed populations at initialization", dict(mismatch), flush=True)
    # Audit exactly the profiles in the versioned archive. The population
    # generator is evaluated separately from the subsequent steps.
    counts = Counter()
    rows = []
    for p in people:
        j = p["id"]
        w = generate_event_table(p, start_date=START_DATE, num_days=NUM_DAYS, base_seed=t)
        f, z = public_sources(p, w, t)
        doc = parser.scrub(render_full_memory(z))
        prefix = f"benchmark/seeds/{s}/{j}/"
        for m in d.SOURCES:
            counts[m] += int(f[m] == a.read(prefix + f"structural_sources/{m}.json"))
        counts["english"] += int(doc == md.visible(a, s, j))
        counts["grid"] += int(d.compute_all_mu(z) == a.direct(s, j))
        g = compute_all_ground_truths(w, p, z)
        counts["answers"] += int(g == a.read(prefix + "ground_truth.json"))
        rows.append((j, effective(t, j), hashof(w), hashof(doc), hashof(g)))
        if len(rows) % 120 == 0:
            print(s, len(rows), dict(counts), flush=True)
    assert len(counts) == 8 and set(counts.values()) == {480}
    result = dict(
        seed=s,
        root=root,
        profiles=hashof(people),
        generated=hashof(fresh),
        mismatch=mismatch,
        counts=counts,
        checks=rows,
        source=d.OFFICIAL,
        code=identity(__file__),
    )
    commit(OUT / (s + ".json"), result)
    print(hashof(result))


def inventory(a):
    streams = defaultdict(list)
    for s in d.SEEDS:
        _, root = profile_map(a, s)
        streams[root].append((s, "population", "profiles"))
        for pid in a.map:
            for label, index in zip(("events", *MODES), effective(int(s[1:]), pid), strict=True):
                streams[index].append((s, pid, label))
    return streams


def clusters(a, streams):
    # Treat identical identifiers as fixed clusters across releases even
    # if the person parameters were generated anew. Union any two IDs
    # with a common random input, including paths through training rows.
    parent = {pid: pid for pid in a.map}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for family in streams.values():
        if len(family) < 2:
            continue
        assert not any(name == "profiles" for _, _, name in family)
        root = find(family[0][1])
        for _, bid, _ in family[1:]:
            parent[find(bid)] = root
    return {x: find(x) for x in a.map}


def bootstrap(hits, labels, keep, rng):
    pairs = plan.contrasts()
    # Tests for the 18 original comparisons. Cluster resampling retains
    # all selected versions and questions and weights them equally.
    diffs = np.stack([(hits[x] - hits[y]).mean(-1) for x, y in pairs], axis=-1)
    _, z = np.unique(labels, return_inverse=True)
    n = z.max() + 1
    assert diffs.shape == (4, len(z), len(pairs)) and keep.shape == diffs.shape[:-1]
    pk = np.eye(n)[z]
    weights = pk.T @ keep.sum(0)
    sums = pk.T @ (keep[..., None] * diffs).sum(0)
    ix = weights > 0
    n = int(ix.sum())
    sums, weights = sums[ix], weights[ix]
    avg = sums.sum(0) / weights.sum()
    np.testing.assert_allclose(avg, diffs[keep].mean(0), atol=1e-14)
    sampled = rng.multinomial(n, np.ones(n) / n, size=20000)
    estimates = (sampled @ sums) / (sampled @ weights)[:, None]
    sd = estimates.std(0, ddof=1)
    assert (sd > 1e-10).all()
    q = np.quantile(np.max(abs((estimates - avg) / sd), axis=1), 0.95)
    stats = [
        dict(a=x, b=y, gap=v, sd=se, lo=v - q * se, hi=v + q * se) for (x, y), v, se in zip(pairs, avg, sd, strict=True)
    ]
    return dict(rows=int(weights.sum()), clusters=n, largest=int(weights.max()), critical=q, stats=stats)


def study():
    a = d.resources()
    seedlist = inventory(a)
    run = {}
    for s in d.SEEDS:
        z = load(OUT / (s + ".json"))
        assert z["code"] == identity(__file__) and z["seed"] == s and set(z["counts"].values()) == {480}
        run[s] = z
    assert len({k[2] for z in run.values() for k in z["checks"]}) == 1920
    assert len({k[3] for z in run.values() for k in z["checks"]}) == 1920
    events = Counter()
    shared = Counter()
    rows = {k: np.zeros((4, 120), bool) for k in ["train_same", "other_same", "train_any", "other_any", "test_any"]}
    idx = {pid: i for i, pid in enumerate(a.ids["test"])}
    for f in seedlist.values():
        if any(m == "events" for _, _, m in f):
            events[sum(m == "events" for _, _, m in f)] += 1
        if len(f) < 2:
            continue
        shared[tuple(sorted(m for _, _, m in f))] += 1
        for s, j, _ in f:
            if j not in idx:
                continue
            for v, p, _ in f:
                if (s, j) == (v, p):
                    continue
                pos = d.SEEDS.index(s), idx[j]
                if p in idx:
                    rows["test_any"][pos] = True
                else:
                    rows["other_any"][pos] = True
                    if v == s:
                        rows["other_same"][pos] = True
                    if a.map[p] == "train":
                        rows["train_any"][pos] = True
                        if v == s:
                            rows["train_same"][pos] = True
    labor = clusters(a, seedlist)
    names = [labor[j] for j in a.ids["test"]]
    rng = np.random.default_rng(571021)
    _, hits, _ = report.collect()
    masks = dict(
        full=np.ones((4, 120), bool),
        no_same=~rows["other_same"],
        no_any=~rows["other_any"],
        unique=~(rows["other_any"] | rows["test_any"]),
    )
    analysis = {k: bootstrap(hits, names, v, rng) for k, v in masks.items()}
    result = dict(
        source=d.DATA,
        code=identity(__file__),
        replays={k: hashof(v) for k, v in run.items()},
        graph=hashof(names),
        multiplicity={str(k): v for k, v in events.items()},
        streams=len(seedlist),
        overlaps={"/".join(k): v for k, v in shared.items()},
        affected={k: v.sum(1).tolist() for k, v in rows.items()},
        summary=analysis,
    )
    print({k: v for k, v in result.items() if k not in ("summary", "code", "source", "graph", "replays")})
    for k, x in analysis.items():
        print(
            k,
            x["rows"],
            x["clusters"],
            x["largest"],
            [(v["b"], *[round(100 * v[j], 3) for j in ("gap", "lo", "hi")]) for v in x["stats"][:5]],
        )
    commit(OUT / "diagnostic.json", result)
    print(hashof(result))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("audit", "replay"))
    arg.add_argument("version", choices=(*d.SEEDS, "all"), nargs="?", default="all")
    args = arg.parse_args()
    if args.action == "replay":
        for s in d.SEEDS if args.version == "all" else [args.version]:
            replay(s)
    else:
        study()
