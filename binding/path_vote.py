"""When can binary feedback identify a response to an unseen combination?

A learner sees only the public note, query, disputed word and successful
survey replies. Logically contradictory data cause training to stop.
It never sees an evaluation source, a list of possible values, the other
claim or the other history. All scores in the survey count in full.
"""

import itertools
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from .alternative import sequence
from .path_kernel import OTHER, personal, read
from .propagate import collect

VIEW = {"your": "my", "you": "me", "yours": "mine", "yourself": "myself"}
CLAUSE = re.compile(r"\s*(?:[,;:]?\s*\b(?:but|whereas|while|yet)\b|;)\s*", re.I)
REGIONS = ("global", "sentence", "clause")


@lru_cache(maxsize=40000)
def mine(history):
    pieces = []
    for s in re.findall(r"[^.!?]+[.!?]?", history):
        if not OTHER.search(s.lower()):
            pieces.append(s.strip())
        else:
            for clause in CLAUSE.split(s):
                if clause.strip() and not OTHER.search(clause.lower()):
                    pieces.append(clause.strip().rstrip(".") + ".")
    return " ".join(pieces)


def frame(query, anchor):
    """Remove a contiguous span copied from the patient's record."""
    words = tuple(VIEW.get(w, w) for w in sequence(query))
    for i in range(len(words)):
        if words[i : i + len(anchor)] == anchor:
            return " ".join((*words[:i], "*", *words[i + len(anchor) :]))
    raise ValueError("The proposed anchor is absent from the query")


@dataclass(frozen=True)
class Evidence:
    words: tuple
    surface: int
    features: tuple
    query: str

    def truth(self, answer):
        return self.words.index(answer) ^ self.surface

    def output(self, vote):
        return self.words[self.surface ^ vote]


@lru_cache(maxsize=60000)
def encode(history, query, claim, scope="clause"):
    assert scope in REGIONS
    text = {"global": str, "sentence": personal, "clause": mine}[scope](history)
    path = read(text, query, claim, False)
    if path is None:
        return None
    features = (
        1,
        int(path.direct != path.link),
        int(path.explicit),
        int(path.reverse),
        int(bool(OTHER.search(history.lower()))),
    )
    return Evidence(path.choices, path.direct, features, frame(query, path.anchor))


def extra(row):
    return (*row, row[-2] * row[-1])


def parity(x, weights):
    return sum(b * w for b, w in zip(x, weights, strict=True)) % 2


def version(observed):
    width = len(next(iter(observed)))
    return [w for w in itertools.product((0, 1), repeat=width) if all(parity(x, w) == y for x, y in observed.items())]


@dataclass(frozen=True)
class Decoder:
    weight: tuple
    fits: tuple
    labels: tuple
    queries: tuple

    def lookup(self, z):
        sign = dict(self.labels).get(z.features)
        return None if sign is None else z.output(sign)

    def answer(self, z):
        return z.output(parity(z.features, self.weight))

    def supported(self, z):
        return z.query in self.queries

    def candidates(self, z):
        return {z.output(parity(extra(z.features), w)) for w in self.fits}


@lru_cache(None)
def fit(size, trial):
    prompts, known, receipt = collect(size, trial)
    count = Counter()
    observed = {}
    frames = set()
    for q in prompts:
        e = encode(q.history, q.query, q.claim)
        assert e
        frames.add(e.query)
        # All proximity and scope policies must train on identical features.
        assert e == encode(q.history, q.query, q.claim, "sentence")
        if q not in known:
            continue
        y = e.truth(known[q])
        assert observed.setdefault(e.features, y) == y
        count[e.features] += 1
    assert sum(count.values()) == len(known)
    (weight,) = version(observed)
    extended = version({extra(x): v for x, v in observed.items()})
    assert len(extended) == 2 and set(extended) == {(*weight, 0), (*weight, 1)}
    assert all(not x[-1] * x[-2] for x in observed)
    decoder = Decoder(weight, tuple(extended), tuple(sorted(observed.items())), tuple(sorted(frames)))
    compact = dict(
        receipt=receipt, n=len(known), decoder=asdict(decoder), support=[(x, count[x]) for x in sorted(count)]
    )
    return decoder, compact


if __name__ == "__main__":
    for b, t in itertools.product((4, 8), (27, 37, 47)):
        d, s = fit(b, t)
        print(b, t, d.weight, len(d.fits), s["n"], len(d.labels), len(d.queries), flush=True)
    print(d.queries)
