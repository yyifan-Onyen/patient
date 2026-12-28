"""Learn a selective reader entirely from an eight-draw masked-word survey.

The only training observations are public masked inputs and rewarded words.
The selector may see history and the masked query, never the proposed word.
No dataset flag, episode identifier or counterpart is available at prediction.
"""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from .alternative import sequence
from .curriculum import quality
from .involution import Input
from .path_kernel import read
from .path_vote import VIEW, encode, extra, frame, mine, parity, version
from .sample import OUT, seed
from .task import cases, standard, user

BUDGET = 8192


def survey(b, t):
    """Reward service boundary. Return only public readings, and answers earned by a hit."""
    receipts = []
    prompts = []
    path = OUT / f"train-{b}-recall-{t}.jsonl"
    with path.open() as f:
        for i, r in enumerate(cases("train")):
            public = Input(*(r[k] for k in ("life", "style", "history", "query")))
            raw = user(asdict(public) | {"turn": ""}, "recall")
            assert raw == user(r, "recall")
            dig = hashlib.sha256(raw.encode()).hexdigest()
            words = set()
            for k in range(8):
                s = json.loads(next(f))
                assert (s["prompt_hash"], s["idx"], s["k"], s["seed"]) == (
                    dig, i, k, seed("samples", "train", t, i, k)
                )
                ok = int(s["finish"] == "stop" and quality(r, s["text"], "recall"))
                receipts.append(ok)
                if ok:
                    words.add(standard(s["text"]))
            assert len(words) <= 1
            prompts.append((public.history, public.query, next(iter(words), None)))
        assert not f.read()
    assert len(receipts) == BUDGET
    return prompts, dict(sha=hashlib.sha256(bytes(receipts)).hexdigest(), hits=sum(receipts), n=len(receipts))


@dataclass(frozen=True)
class Proposal:
    features: tuple
    pair: tuple
    direction: int
    signature: str
    score: float
    distance: float

    def answer(self, weights):
        return self.pair[self.direction ^ parity(self.features, weights)]


@lru_cache(maxsize=20000)
def detect(history, query):
    """Collect mutual context matches. Only the query, never the suggestion, guides the search."""
    text = mine(history)
    found = {}
    for anchor in Input("", "", text, query).candidates():
        p = read(text, query, anchor, False)
        if p is None or p.choices in found:
            continue
        v = encode(history, query, anchor, "clause")
        assert v.words == p.choices and v.query == frame(query, p.anchor)
        assert v.surface == p.direct
        found[v.words] = Proposal(v.features, v.words, v.surface, v.query, p.quality, p.distance)
    return tuple(found.values())


@lru_cache(None)
def learn(b, t):
    entries, receipt = survey(b, t)
    points = {}
    frames = set()
    tally = Counter()
    for h, q, target in entries:
        if target is None:
            continue
        fits = [z for z in detect(h, q) if target in z.pair]
        if len(fits) != 1:
            tally["ambiguous"] += 1
            continue
        z = fits[0]
        frames.add(z.signature)
        sign = z.direction ^ z.pair.index(target)
        assert points.setdefault(z.features, sign) == sign
        tally["positive_records"] += 1
    (w,) = version(points)
    extended = version({extra(x): y for x, y in points.items()})
    assert len(extended) == 2
    return dict(
        weights=w, variants=tuple(extended), frames=tuple(sorted(frames)), table=tuple(sorted(points.items())),
        counts=dict(tally), receipt=receipt,
    )


@lru_cache(maxsize=20000)
def matches(query, frames):
    # A contiguous, nonempty phrase must replace a single *.
    q = tuple(VIEW.get(w, w) for w in sequence(query))
    for f in frames:
        left, _, right = f.partition("*")
        a, b = tuple(left.split()), tuple(right.split())
        if len(q) > len(a) + len(b) and q[:len(a)] == a and q[len(q)-len(b):] == b:
            return True
    return False


def preference(z, order):
    weights = {"Q": z.score, "L": z.features[2], "D": -z.distance, "G": z.score / (1 + z.distance),
               "A": int(z.score >= 1.5)}
    return tuple(weights[name] for name in order)


def predict(rule, h, q, order="LDQ", consensus=False):
    if not matches(q, rule["frames"]):
        return None
    available = [z for z in detect(h, q) if z.signature in rule["frames"]]
    if not available:
        return None
    best = max(preference(z, order) for z in available)
    tied = [z for z in available if preference(z, order) == best]
    if consensus:
        outputs = {z.pair[z.direction ^ parity(extra(z.features), w)] for z in tied for w in rule["variants"]}
    else:
        outputs = {z.answer(rule["weights"]) for z in tied}
    return next(iter(outputs)) if len(outputs) == 1 else None


def examine():
    for b in (4, 8):
        for t in (27, 37, 47):
            d = learn(b, t)
            print(b, t, d["counts"], d["weights"], d["receipt"]["hits"], d["frames"])
    for part, alt in (("train", False), ("tune", False), ("tune", True), ("dev", False), ("dev", True)):
        rows = cases(part, paraphrase=alt)
        answers = [predict(d, r["history"], r["query"]) for r in rows]
        ok = [y == r["target"] for y, r in zip(answers, rows, strict=True)]
        print(part, alt, len(ok), sum(ok), answers.count(None), sum(all(ok[i:i+4]) for i in range(0, len(ok), 4)))
        errors = [i for i in range(0, len(rows), 4) if not ok[i]]
        if errors:
            j = errors[0]
            u = rows[j]
            print(u["history"], u["query"], answers[j], u["target"])
            print(detect(u["history"], u["query"]))


if __name__ == "__main__":
    examine()
