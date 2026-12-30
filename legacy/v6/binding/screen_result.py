"""Compare construction choices at fixed design, using matched histories and readers."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

from . import prose, transpose
from . import screen_study as study
from .assessment import identity
from .diagnostics import infer
from .freeze import commit, hashof, load
from .involution import combine
from .pair_mass_study import read
from .sample import seed

OPEN = ("plain", "complete", "transposed")
PRIMARY = (*OPEN, "pair-plain", "pair-complete")
METRICS = (*PRIMARY, "lost-plain", "lost-complete", "end-certificate", "end-change", "exo-regress", "exo-gain")


@lru_cache(None)
def screens():
    truth = {}
    for judge in ("granite", "q14"):
        heard = {}
        with (prose.STORE / (judge + ".jsonl")).open() as f:
            for x in map(json.loads, f):
                key = x["id"], x["draw"], x["h"]
                assert key not in heard and x["author"] == judge
                heard[key] = x["text"].lower().strip().strip('.,?!"* ') if x["finish"] == "stop" else ""
        truth[judge] = heard
    return truth


def catalog(part):
    pairs = study.data(part)
    cards = {d["id"]: d for d in prose.designs() if d["split"] == part}
    selected_rows, selected_docs = transpose.inputs(part, "prose")
    selected = {row["group"]: j for j, row in enumerate(selected_rows[::4])}
    eligible = defaultdict(list)
    for j in range(0, len(pairs), 2):
        block = pairs[j : j + 2]
        first = block[0][0]
        key = first["id"]
        draft = first["draw"]
        label = tuple(r["target"] for r, _ in block)
        approved = {k: all(v[key, draft, h] == label[h] for h in (0, 1)) for k, v in screens().items()}
        approved["both"] = all(approved.values())
        eligible[key].append(dict(j=j, draw=draft, accepted=approved, outcomes=label, used=False, designed=key))
    kept = {k for k, z in eligible.items() if any(q["accepted"]["both"] for q in z)}
    assert kept == set(selected)
    for key, k in selected.items():
        options = sorted(eligible[key], key=lambda x: seed("select-prose", x["draw"], key))
        same = [
            q
            for q in options
            if q["accepted"]["both"] and [pairs[q["j"] + h][1] for h in (0, 1)] == selected_docs[2 * k : 2 * k + 2]
        ]
        assert same
        same[0]["used"] = True
        same[0]["index"] = k
        assert same[0]["outcomes"] == tuple(x["target"] for x in selected_rows[4 * k : 4 * k + 4 : 2])
    totals = {
        k: sum(x["accepted"][k] for items in eligible.values() for x in items) for k in ("granite", "q14", "both")
    }
    assert list(totals.values()) == ([971, 1094, 927] if part == "dev" else [3793, 4388, 3641])
    shared = {k: (v["source"], v["rel"]) for k, v in cards.items()}
    summary = dict(
        registered=len(cards),
        available=len(eligible),
        both=len(selected),
        drafts=len(pairs) // 2,
        totals=totals,
        without_pass=len(eligible) - len(selected),
    )
    print(part, summary, flush=True)
    return eligible, shared, summary, selected_docs


def readblocks(part, b):
    cost = defaultdict(Counter)
    files = {}
    schedule = []
    for shard in range(study.SHARDS[b]):
        schedule.extend(study.units(b, part, shard))
    rows, restricted = [], []
    for j, records in sorted(schedule):
        p = study.path(b, part, j)
        z = load(p)
        assert z["meta"] == study.meta(b, part, j, [doc for _, doc in records])
        assert len(z["rows"]) == len(z["oracle"]) == len(records)
        for (r, doc), actual, upper in zip(records, z["rows"], z["oracle"], strict=True):
            pair = actual["words"]
            check = combine(pair, actual["observed"], actual["intervention"])
            assert all(check[k] == actual[k] for k in check)
            assert len(pair) == len(set(pair)) == 2
            assert set([*pair, actual["complete"]]) <= set(doc.candidates())
            assert actual["terminal"] >= actual["first_complete"]
            assert actual["terminal"] <= max(actual["observed"].values())
            assert actual["certified"] == (actual["first_complete"] > min(actual["observed"].values()))
            assert all(
                upper[k] in r["choices"] and (actual[k] not in r["choices"] or upper[k] == actual[k])
                for k in ("complete", "plain")
            )
        for name, c in z["cost"].items():
            cost[name].update(c)
        files[p.name] = identity(str(p))
        rows.extend(z["rows"])
        restricted.extend(z["oracle"])
    assert len(rows) == len(study.data(part))
    return rows, restricted, dict(cost), files


def stats(answer, bound, true):
    def both(block, k):
        return int(all(r[k] == value for r, value in zip(block, true, strict=True)))

    out = {k: both(answer, k) for k in OPEN}
    for k in ("complete", "plain"):
        out["pair-" + k] = both(bound, k)
        out["lost-" + k] = out["pair-" + k] - out[k]
        assert out["lost-" + k] in (0, 1)
    out["end-certificate"] = mean(r["certified"] for r in answer)
    out["end-change"] = mean(r["plain"] != r["complete"] for r in answer)
    out["exo-regress"] = int(out["plain"] > out["transposed"])
    out["exo-gain"] = int(out["plain"] < out["transposed"])
    assert set(out) == set(METRICS)
    return out


def aggregate(families, shared, condition):
    people = defaultdict(lambda: defaultdict(list))
    count = 0
    for key, choices in families.items():
        group = choices[condition]
        if not group:
            continue
        count += 1
        person, _ = shared[key]
        for k in METRICS:
            people[person][k].append(mean(z[k] for z in group))
    if not people:
        return {}, dict(count=0)
    persons = {h: {k: mean(v) for k, v in rec.items()} for h, rec in people.items()}
    table = {k: mean(x[k] for x in persons.values()) for k in METRICS}
    return persons, dict(scores=table, designs=count, people=len(persons))


def compare(part, b):
    eligible, shared, scope, docs = catalog(part)
    z, oracle, cost, files = readblocks(part, b)
    previous, archived = read(b, part, f"frozen-{b}", "prose", docs)
    families = {}
    failures = {}
    replay = Counter()
    for key, group in eligible.items():
        block = defaultdict(list)
        for x in group:
            j = x["j"]
            values = stats(z[j : j + 2], oracle[j : j + 2], x["outcomes"])
            block["any"].append(values)
            for judge, accepted in x["accepted"].items():
                if accepted:
                    block[judge].append(values)
            if x["used"]:
                block["selected"].append(values)
                h = x["index"] * 2
                for k in ("plain", "transposed"):
                    replay[k] += sum(z[j + u][k] != previous[h + u][k] for u in (0, 1))
                    before = all(previous[h + u][k] == x["outcomes"][u] for u in (0, 1))
                    replay[k + "-joint"] += int(before != bool(values[k]))
        if block["both"]:
            assert len(block["selected"]) == 1
            families[key] = block
        else:
            failures[key] = block
    assert len(families) == scope["both"] and len(failures) == scope["without_pass"]
    by_screen = {}
    data = {}
    for condition in ("any", "granite", "q14", "both", "selected"):
        data[condition], by_screen[condition] = aggregate(families, shared, condition)
    _, no_pass = aggregate(failures, shared, "any")
    _, total = aggregate(families | failures, shared, "any")
    contrasts = {}
    for left, right in (
        ("both", "any"),
        ("selected", "any"),
        ("selected", "both"),
        ("granite", "any"),
        ("q14", "any"),
        ("q14", "granite"),
    ):
        assert set(data[left]) == set(data[right])
        contrasts[left + "-" + right] = {
            k: infer([data[left][h][k] - data[right][h][k] for h in sorted(data[left])]) for k in PRIMARY
        }
    print(b, part, "matched", len(families), "CPU/GPU differences", dict(replay), flush=True)
    for k, v in by_screen.items():
        print(k, *(f"{name}={v['scores'][name] * 100:.2f}" for name in PRIMARY))
    return dict(
        size=b,
        part=part,
        scope=scope,
        scores=by_screen,
        no_pass=no_pass,
        all_eligible=total,
        contrast=contrasts,
        replay=dict(replay),
        histories=len(docs),
        usage=cost,
        plan=study.locked(),
        reads=files,
        original=archived["record"],
        code=identity(__file__),
    )


def selftest():
    for part in study.SPLITS:
        eligible, shared, scope, _ = catalog(part)
        families = {}
        for identifier, group in eligible.items():
            d = defaultdict(list)
            for x in group:
                truth = x["outcomes"]
                rows = [dict(plain=g, complete=g, transposed=truth[1 - u], certified=True) for u, g in enumerate(truth)]
                value = stats(rows, rows, truth)
                assert value["plain"] == value["complete"] == value["exo-regress"] == 1 and value["transposed"] == 0
                if x["used"]:
                    d["selected"].append(value)
            families[identifier] = d
        _, summary = aggregate(families, shared, "selected")
        assert summary["designs"] == scope["both"] and summary["scores"]["pair-complete"] == 1
        print("verified reader decomposition", part, summary["people"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("check", "dev", "test"))
    cli.add_argument("--sizes", nargs="+", type=int, choices=(4, 8), default=(4, 8))
    args = cli.parse_args()
    if args.mode == "check":
        selftest()
    else:
        for size in args.sizes:
            doc = compare(args.mode, size)
            commit(study.ROOT / "estimates" / f"{args.mode}-{size}.json", doc)
            print(hashof(doc))
