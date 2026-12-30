"""Find the most likely alternative to a proposed word, based on syntax alone.

The visible proposal is used only to locate a contrast. No companion
history, list of possible answers, reference word or case ID is available.
"""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean

from .involution import visible
from .results import material
from .transfer import observed, quoted

WINDOW = 5
ALL = re.compile(r"[a-zA-Z0-9]+|[^\sa-zA-Z0-9]")


def proposal(s, c):
    _, value = (quoted if c in ("dialogue", "prose") else observed)(s)
    return value


@lru_cache(maxsize=20000)
def sequence(s):
    t = ALL.findall(s.lower())
    return tuple(t)


def context(tokens, x, y):
    """Direct local matches in both directions. Never inspect word identity."""
    i, j = tokens.index(x), tokens.index(y)

    def scan(step):
        hits = []
        for d in range(1, WINDOW + 1):
            a, b = i + d * step, j + d * step
            if min(a, b) < 0 or max(a, b) >= len(tokens) or tokens[a] in (x, y) or tokens[b] in (x, y):
                hits.append((0, 0))
            else:
                same = int(tokens[a] == tokens[b])
                hits.append((same, int(same and tokens[a].isalnum())))
        return hits

    return scan(-1), scan(1)


def score(tokens, x, y):
    left, right = context(tokens, x, y)
    # Matching an immediately adjacent lexical item is worth more than all
    # more distant matches on the same side. Punctuation remains informative.
    mass = 0.0
    for side in (left, right):
        mass += sum((2 * same + word) * 4.0 ** (-d) for d, (same, word) in enumerate(side, 1))
    return mass


@dataclass(frozen=True)
class Alternative:
    pair: tuple
    unique: bool
    mutual: bool
    quality: float


@lru_cache(maxsize=28000)
def propose(h, x):
    if x not in h.candidates():
        return Alternative((), False, False, 0.0)
    tokens = sequence(h.history)
    counts = Counter(tokens)
    legal = [w for w in h.candidates() if counts[w] == counts[x] and w.isdigit() == x.isdigit()]
    if len(legal) < 2:
        return Alternative((), False, False, 0.0)

    def rank(k):
        values = sorted(((score(tokens, k, v), v) for v in legal if v != k), key=lambda t: -t[0])
        accepted = []
        for p, w in values:
            if h.swap(k, w).swap(k, w) == h:
                accepted.append((p, w))
            if len(accepted) == 2:
                break
        return accepted

    def separated(z):
        return bool(z) and (len(z) == 1 or z[0][0] > z[1][0])

    queries = rank(x)
    if not queries:
        return Alternative((), False, False, 0.0)
    val, y = queries[0]
    inv = rank(y)
    pair = tuple(w for w in h.candidates() if w in {x, y})
    return Alternative(pair, separated(queries), separated(queries) and separated(inv) and inv[0][1] == x, val)


def diagnostic(rows, c):
    flags = []
    for r in rows:
        x = proposal(r["turn"], c)
        h = visible(r, c)
        o = propose(h, x)
        truth = int(set(o.pair) == set(r["choices"]))
        if o.mutual:
            a, b = o.pair
            y = a if b == x else b
            assert propose(h, y) == o
        flags.append((truth, int(o.mutual), int(o.mutual and truth)))
    n = len(flags)
    print(
        c,
        n,
        tuple(round(mean(t) * 100, 1) for t in zip(*flags, strict=True)),
        [sum(all(s[i] for s in flags[j : j + 4]) for j in range(0, n, 4)) for i in range(3)],
        flush=True,
    )


if __name__ == "__main__":
    from .task import cases

    diagnostic(cases("pilot"), "main")
    for task in ["main", "paraphrase", "dialogue", "prose"]:
        diagnostic(material("dev", task), task)
