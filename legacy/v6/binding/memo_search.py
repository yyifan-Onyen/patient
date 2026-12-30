"""An exact search over possible hidden disagreements of two accounts.

The only language model input here is a pair of note texts and a blank.
The update, proposal, names of recordings, alternative instances and
annotations are unavailable to this search. Each oracle call uses *one*
note, possibly after a proposed exchange of two words. Each score must
be nonpositive. No conditional independence of the notes is presumed.
"""

import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

from .involution import TOKEN, Input


@dataclass(frozen=True)
class Notes:
    first: Input
    second: Input

    def both(self):
        assert self.first.query == self.second.query
        return self.first, self.second

    def pool(self):
        """Order by position in the first note, with a reversible swap."""
        one, two = self.both()
        counts = [Counter(x.lower() for x in TOKEN.findall(y.history)) for y in self.both()]
        allow = set(two.candidates())
        # Input.swap preserves lowercase or initial capitals. Leave mixed-case
        # acronyms intact so every admissible exchange really is reversible.
        blocked = {w.lower() for y in self.both() for w in TOKEN.findall(y.history) if not (w.islower() or w.istitle())}
        words = [w for w in one.candidates() if w in allow - blocked and all(c[w] == 1 for c in counts)]
        assert len(words) >= 2 and len(set(words)) == len(words)
        return tuple(words)

    def swap(self, x, y):
        return Notes(*(n.swap(x, y) for n in self.both()))


class Visit(NamedTuple):
    pair: tuple[str, str]
    bound: float
    forward: float
    reverse: float


def validate(pair, tables):
    assert len(tables) == 2
    for t in tables:
        assert set(t) == set(pair)
        assert all(math.isfinite(x) and x <= 0 for x in t.values())


def upper(words, scores):
    validate(words, scores)
    a, b = scores
    items = []
    for x, y in itertools.combinations(words, 2):
        u = math.fsum((a[x], b[y]))
        v = math.fsum((a[y], b[x]))
        items.append(Visit((x, y), max(u, v), u, v))
    return sorted(items, key=lambda z: -z.bound)


def extend(pair, scores, other):
    x, y = pair
    validate(pair, other)
    a, b = scores
    c, d = other
    return (math.fsum([a[x], b[y], c[y], d[x]]), math.fsum([a[y], b[x], c[x], d[y]]))


def indices(words):
    return {w: j for j, w in enumerate(words)}


def maximizing(words, choices):
    """Break ties by the two places, in order. Renaming cannot affect them."""
    idx = indices(words)
    u = min(choices, key=lambda t: (-choices[t], idx[t[0]], idx[t[1]]))
    return u, choices[u]


class Search:
    """One search state per problem. Independent of any other input."""

    def __init__(self, words, scores):
        self.words = tuple(words)
        self.base = scores
        self.plan = upper(words, scores)
        self.seen = []
        self.values = {}
        self.best = -math.inf

    def next(self):
        """Strict comparison. Ties must be resolved by a common ordering."""
        if len(self.seen) == len(self.plan):
            return None
        q = self.plan[len(self.seen)]
        if q.bound < self.best:
            return None
        return q.pair

    def add(self, pair, other):
        assert self.next() == pair
        q = self.plan[len(self.seen)]
        f, r = extend(pair, self.base, other)
        assert f <= q.forward and r <= q.reverse
        self.values[pair] = f
        self.values[pair[::-1]] = r
        self.best = max(self.best, f, r)
        self.seen.append(dict(pair=list(pair), replies=list(other)))

    def result(self):
        assert self.next() is None and self.seen
        pair, value = maximizing(self.words, self.values)
        fwd = self.plan[0]
        head = fwd.pair if fwd.forward >= fwd.reverse else fwd.pair[::-1]
        near, _ = maximizing(self.words, {k: self.values[k] for k in (fwd.pair, fwd.pair[::-1])})
        first, second = self.base
        plain = (max(self.words, key=first.__getitem__), max(self.words, key=second.__getitem__))
        difference = {k: first[k] - second[k] for k in self.words}
        contrasts = {(x, y): difference[x] - difference[y] for x, y in itertools.permutations(self.words, 2)}
        diff, _ = maximizing(self.words, contrasts)
        assert value == self.best
        return dict(
            independent=list(plain),
            distinct=list(head),
            contrast=list(diff),
            first_pair=list(near),
            exact=list(pair),
            value=value,
            tied=sum(z == value for z in self.values.values()),
            strict=sum(z.bound > value for z in self.plan),
            visits=len(self.seen),
            total=len(self.plan),
        )

    def receipt(self):
        return dict(pool=list(self.words), original=list(self.base), trace=self.seen, out=self.result())


def verify(record, words=None):
    if words is not None:
        assert record["pool"] == list(words)
    job = Search(record["pool"], record["original"])
    for trial in record["trace"]:
        job.add(tuple(trial["pair"]), trial["replies"])
    assert job.receipt() == record
    return job.result()


def run(notes, scores, oracle):
    """Request one pair per active search. Stop each search independently."""
    assert len(notes) == len(scores) > 0
    jobs = [Search(n.pool(), s) for n, s in zip(notes, scores, strict=True)]
    while pending := [(i, k) for i, j in enumerate(jobs) if (k := j.next()) is not None]:
        texts = []
        labels = []
        for idx, pair in pending:
            changed = notes[idx].swap(*pair)
            assert changed.swap(*pair) == notes[idx]
            assert set(changed.pool()) == set(jobs[idx].words)
            texts.extend(changed.both())
            labels.extend([pair, pair])
        out = oracle(texts, labels)
        for (i, k), u, v in zip(pending, out[::2], out[1::2], strict=True):
            jobs[i].add(k, (u, v))
    return [x.receipt() for x in jobs]


def test():
    rng = random.Random(241750)

    def scalar(step):
        if step % 4 == 0:
            return float(rng.choice((0, -1, -2)))
        return rng.uniform(-20.0, -1.0e-6)

    n = 0
    queries = 0
    available = 0
    tied = 0
    for size in range(2, 11):
        words = tuple("abcdefghij"[:size])
        for t in range(201):
            orig = [{w: scalar(t) for w in words} for _ in range(2)]
            replies = {p: [{w: scalar(t) for w in p} for _ in range(2)] for p in itertools.combinations(words, 2)}
            all_scores = {}
            for (x, y), (left, right) in replies.items():
                for a, b in ((x, y), (y, x)):
                    all_scores[a, b] = math.fsum((orig[0][a], orig[1][b], left[b], right[a]))
            pair, value = maximizing(words, all_scores)
            job = Search(words, orig)
            while (p := job.next()) is not None:
                job.add(p, replies[p])
            result = verify(job.receipt(), words)
            assert tuple(result["exact"]) == pair and result["value"] == value
            assert result["strict"] <= result["visits"] <= result["total"]
            if t % 4:
                assert result["strict"] == result["visits"]
            tied += int(result["tied"] > 1)
            queries += result["visits"]
            available += result["total"]
            n += 1
    print("exact", n, "ties", tied, "queries", queries, "possible", available, flush=True)
    h = Notes(
        Input("bg", "style", "I put my bag on the table by the chair and took a photo.", "the bag was on the ___"),
        Input("bg", "style", "I slung the bag over a chair, saw a table and a photo.", "the bag was on the ___"),
    )
    assert {"chair", "table", "photo"} <= set(h.pool())
    docs = [h, h.swap("table", "chair")]
    table = [({w: -1.0 for w in q.pool()}, {w: -1.0 for w in q.pool()}) for q in docs]
    rows = run(docs, table, lambda texts, pairs: [{w: -2.0 for w in p} for p in pairs])
    for q, r in zip(docs, rows, strict=True):
        assert verify(r, q.pool())["exact"] == list(q.pool())[:2]
    print("local, reversible, position tie and batch tests passed")


if __name__ == "__main__":
    test()
