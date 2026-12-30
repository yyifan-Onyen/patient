"""Account for every synthetic history, including rejected ones.

All comparisons use construction data only. No response from a system under
study is read by this program.
"""

import json
from collections import Counter, defaultdict

from .assessment import identity
from .freeze import commit
from .overlap import phrase_index
from .prose import STORE, designs, population, reviews
from .task import cards, cases
from .transfer import quoted, words


def read(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def history_frame(r):
    mask = set(r["choices"])
    return tuple("VALUE" if x in mask else x for x in words(r["history"]))


def audit():
    sources = {d["id"]: d for d in designs()}
    stages = defaultdict(Counter)

    def count(ident, name, n=1):
        d = sources[ident]
        for tag in ("all", d["split"], f"{d['split']}-{d['rel']}"):
            stages[tag][name] += n

    all_draws = read(STORE / "authored.jsonl")
    assert len(all_draws) == 8 * len(sources) == 9600
    assert len({(d["id"], d["draw"]) for d in all_draws}) == len(all_draws)
    for d in all_draws:
        count(d["id"], "authored")
        count(d["id"], "authored_normal_stop", int(d["finish"] == "stop"))
    for ident in sources:
        count(ident, "designed")
    eligible = list(population())
    assert len(eligible) == 11954
    lookup = {}
    costs = {}
    for j in ("granite", "q14"):
        data = read(STORE / (j + ".jsonl"))
        lookup[j] = {}
        assert len(data) == len(eligible)
        for v, prompt in zip(data, reviews(j), strict=True):
            assert v["author"] == j and all(v[k] == x for k, x in prompt.items())
            k = v["id"], v["draw"], v["h"]
            assert k not in lookup[j]
            lookup[j][k] = v["text"].lower().strip().strip('.,?!"* ') if v["finish"] == "stop" else ""
        costs[j] = {key: sum(d[key] for d in data) for key in ("input", "tokens", "seconds")}
    costs["oss"] = {key: sum(d[key] for d in all_draws) for key in ("input", "tokens", "seconds")}
    passed = defaultdict(list)
    for i in range(0, len(eligible), 2):
        pair = eligible[i : i + 2]
        ident, draw = pair[0]["id"], pair[0]["draw"]
        assert [r["h"] for r in pair] == [0, 1]
        assert {(d["id"], d["draw"]) for d in pair} == {(ident, draw)}
        count(ident, "valid_drafts")
        ok = True
        for reader, answers in lookup.items():
            right = [answers[ident, draw, h] == r["target"] for h, r in enumerate(pair)]
            count(ident, reader + "_histories", sum(right))
            count(ident, reader + "_both", int(all(right)))
            ok = ok and all(right)
        if ok:
            passed[ident].append(draw)
            count(ident, "joint_pass")
    for ident in passed:
        count(ident, "available")
    fit = cases("train")
    train_words = {x for r in fit for x in r["choices"]}
    train_pairs = {frozenset(r["choices"]) for r in fit}
    prior = fit[::2]
    prior_frames = set(map(history_frame, prior))
    prior_raw = {tuple(words(r["history"])) for r in prior}
    cohorts = {}
    for s in ("dev", "test"):
        rows = read(STORE / (s + ".jsonl"))
        nearest = phrase_index(prior)
        repeats = Counter()
        ids = set()
        overlaps = {}
        for u in range(0, len(rows), 4):
            a, b, c, d = group = rows[u : u + 4]
            ident = a["group"]
            assert ident not in ids and ident in passed and sources[ident]["split"] == s
            ids.add(ident)
            assert len({r["group"] for r in group}) == 1
            assert len({r["query"] for r in group}) == 1
            assert all(quoted(r["turn"]) == (r["query"], r["claim"]) for r in group)
            assert a["match"] == d["match"] != b["match"] == c["match"]
            assert a["turn"] == c["turn"] and b["turn"] == d["turn"]
            assert a["history"] == b["history"] and c["history"] == d["history"]
            assert Counter(words(a["history"])) == Counter(words(c["history"]))
            assert history_frame(a) == history_frame(c)
            frame = history_frame(a)
            repeats[frame] += 1
            count(ident, "retained")
            count(ident, "masked_prior", int(frame in prior_frames))
            count(ident, "history_prior", int(any(tuple(words(r["history"])) in prior_raw for r in (a, c))))
            count(ident, "pair_in_train", int(frozenset(a["choices"]) in train_pairs))
            count(ident, "both_words_new", int(not set(a["choices"]) & train_words))
            count(ident, "one_or_more_new", int(bool(set(a["choices"]) - train_words)))
            count(ident, "first_claim_true", int(a["match"]))
            jaccard = max(nearest(r["history"]) for r in (a, c))
            overlaps[ident] = jaccard
            count(ident, "jaccard_above_half", int(jaccard >= 0.5))
            count(ident, "masked_word_appears_in_query", int(bool(set(words(a["query"])) & set(a["choices"]))))
        counts = Counter(x["source"] for x in rows[::4])
        assert set(counts) <= {r["patient_id"] for r in cards(s)}
        cohorts[s] = dict(
            distinct_sources=len(counts),
            per_source=dict(Counter(counts.values())),
            normalized_collisions=sum(v - 1 for v in repeats.values()),
            maximum=max(overlaps.values()),
            high_overlap=[k for k, v in overlaps.items() if v >= 0.5],
        )
        prior.extend(rows[::2])
        prior_frames.update(map(history_frame, rows[::2]))
        prior_raw.update(tuple(words(r["history"])) for r in rows[::2])
    doc = dict(
        files={p.name: identity(str(p)) for p in sorted(STORE.glob("*.jsonl"))},
        counts=stages,
        costs=costs,
        cohorts=cohorts,
    )
    commit(STORE / "selection.json", doc)
    for k in ("all", "dev", "test"):
        print(k, dict(stages[k]))
    print(cohorts)


if __name__ == "__main__":
    audit()
