"""After scoring, verify the daily reconstruction against *withheld* event tables.

Event fields used here were never provided to a reader or to a fitting call.
Use a different parser, compare integer decisions and rebuild all paired
predicates. A generated publication table requires all checks to agree.
"""

from argparse import ArgumentParser
from collections import Counter

import numpy as np

from . import title_margin as audit
from . import title_plan as lock
from . import title_score as stats
from .assessment import identity
from .freeze import commit, hashof, load

e = stats.e
r = stats.r
d = stats.d
AUDIT = r.HOME / "audit"
SLOTS = [d.QUESTIONS.index("C2"), d.QUESTIONS.index("F1")]


def direct(scores, active):
    subsets = [i for i in range(16, 30) if scores[i]]
    rate = sum(active[i] for i in subsets) / max(1, len(subsets))
    n = sum(v for i, v in enumerate(active) if not scores[i])
    a = 3 if not subsets else 0 if rate < 0.25 else 1 if rate <= 0.5 else 2
    b = 3 if sum(active) == 0 else 0 if n <= 3 else 1 if n <= 6 else 2
    return [a, b]


def score_events(text, world, recipe, tally):
    # Independently recover the first reported title and unaltered plans.
    planned, words = audit.public(text)
    events = [bool(day["social"]["activities"]) for day in world]
    assert len(events) == len(words) == 30
    known = set(recipe["keep"])
    status = [v in known for v in words]
    for key, real, pred in zip(words, events, status, strict=True):
        kind = "silence" if not key else "selected" if pred else "excluded"
        tally[kind + "/" + str(int(real))] += 1
    return planned, events, status


def release(stamp):
    before = load(lock.PLAN)
    totals = Counter()
    z = d.resources()
    all_correct = []
    for j, s in enumerate(d.SEEDS):
        cfg = before["dictionaries"][s]
        result = np.array(r.record(j - 4, stamp)["outputs"]["First"])
        cast, seed = e.sim.profile_map(z, s)
        people = {x["id"]: x for x in cast}
        for row, k in enumerate(z.ids["test"]):
            person = people[k]
            world = e.sim.generate_event_table(
                person, start_date=e.sim.START_DATE, num_days=e.sim.NUM_DAYS, base_seed=seed
            )
            planned, events, coded = score_events(r.old.md.visible(z, s, k), world, cfg, totals)
            original = direct(planned, events)
            assert [z.label(s, k)[i] for i in SLOTS] == original
            assert direct(planned, coded) == result[row].tolist()
            all_correct.append([int(g == u) for g, u in zip(original, result[row], strict=True)])
    assert sum(totals.values()) == 14400
    return dict(categories=dict(totals), hits=np.sum(all_correct, axis=0).tolist())


def check(batch, stamp, sig):
    location = AUDIT / f"verified-{batch}.json"
    rec = r.record(batch, stamp)
    code = identity(__file__)
    row = load(stats.path(batch))
    assert row["seal"] == sig and row["input_id"] == hashof(rec)
    if not location.exists():
        actors, ok, n = e.sim.generate_personas(seed=e.seed(batch), per_difficulty=160)
        assert ok["passed"] and n == rec["inputs"]["attempt"]
        assert hashof(actors) == rec["inputs"]["profiles"]
        roster = {q["id"]: q for q in actors}
        actual = d.resources().ids["test"]
        setup = load(lock.PLAN)["dictionaries"][r.source(batch)]
        inv = row["prediction_index"]
        assert sorted(inv) == list(range(240))
        datum = rec["inputs"]["checks"]
        tally = Counter()
        aggregates = np.zeros_like(row["counts"])
        for j, pid in enumerate(actual):
            m = roster[pid]
            world, public = e.old.one(m, *e.streams()[batch * 120 + j])
            assert hashof(world) == datum[j]["events"]
            text = e.sim.parser.scrub(e.sim.render_full_memory(public))
            p, latent, detected = score_events(text, world, setup, tally)
            other = p.copy()
            changed = datum[j]["swap"]
            if changed:
                u, v = changed
                assert 16 <= u < v < 30 and p[u] != p[v] and (u >= 23) == (v >= 23)
                other[u], other[v] = other[v], other[u]
            y = [direct(x, latent) for x in (p, other)]
            assert y == row["labels"][j]
            q = [inv[2 * j], inv[2 * j + 1]]
            result = rec["outputs"]["First"]
            assert [direct(x, detected) for x in (p, other)] == [result[x] for x in q]
            a = e.sim.public_sources(m, world, e.streams()[batch * 120 + j][1])[1]
            for k, value in enumerate(other):
                a["planner"][k]["social_target"]["intent"] = value
            votes = [d.compute_all_mu(z) for z in (public, a)]
            same = votes[0] == votes[1]
            assert same == datum[j]["same_grid"]
            for idx, item in enumerate(("C2", "F1")):
                move = y[0][idx] != y[1][idx]
                eq = votes[0][item] == votes[1][item]
                select = [
                    True,
                    move,
                    bool(changed) and not move,
                    move and same,
                    move and eq,
                    move and not same,
                    bool(changed),
                ]
                for i, method in enumerate(r.ARMS):
                    values = rec["outputs"][method]
                    first = values[q[0]][idx] == y[0][idx]
                    second = values[q[1]][idx] == y[1][idx]
                    for k, on in enumerate(select):
                        if on:
                            aggregates[i, k, idx, 0] += int(first and (k == 0 or second))
                            aggregates[i, k, idx, 1] += 1
        assert sum(tally.values()) == 3600
        np.testing.assert_array_equal(row["counts"], aggregates)
        commit(location, dict(code=code, batch=batch, receipt=hashof(row), table=dict(tally)))
    item = load(location)
    assert item["code"] == code and item["receipt"] == hashof(row)
    return item


def run():
    ap = ArgumentParser()
    ap.add_argument("part", choices=("check", "summary"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    sig = lock.sealed()
    stamp = lock.verify()
    assert 0 <= args.start < args.stride <= 16
    result = []
    for b in range(args.start, e.BATCHES, args.stride):
        item = check(b, stamp, sig)
        result.append(item)
        print("cross-checked", b, hashof(item), flush=True)
    if args.part == "summary":
        assert len(result) == e.BATCHES
        totals = sum((Counter(a["table"]) for a in result), Counter())
        assert sum(totals.values()) == 345600
        summary = dict(
            study=stamp,
            code=identity(__file__),
            reports=hashof(result),
            release=release(stamp),
            categories=dict(totals),
        )
        commit(AUDIT / (hashof(summary) + ".json"), summary)
        print(summary, hashof(summary))


if __name__ == "__main__":
    run()
