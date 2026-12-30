"""Recover a missing word using alignment, an optional repeated name and attribution.

The query and the location of the disputed word must be available. The
reader has no access to question templates, relation names, a dictionary
of values, any companion, or an item identifier. Only the *marked query*
front end, shared with the existing neural verification task, knows
how to find a blank in the original notes. Development variant.
"""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .alternative import propose, sequence
from .involution import Input
from .relative_path import spans
from .route import OTHER, RETRACT, nearest, portions

DELIMITERS = ("=", "→", "↦")
FUNCTION = frozenset(
    "i my the a an how in on with for by of to at as this that "
    "what which when why who did do does is are was were and or".split()
)


@dataclass(frozen=True)
class Path:
    choices: tuple
    anchor: tuple
    direct: int
    link: int
    explicit: bool
    reverse: bool
    quality: float
    distance: float


def mentions(tokens, q):
    # Allow an exact phrase anywhere in the masked query. Only shift
    # second-person possessives and pronouns to the patient's viewpoint.
    norm = {"your": "my", "you": "me", "yours": "mine", "yourself": "myself"}
    words = tuple(norm.get(w, w) for w in sequence(q))
    matches = {}
    for i, start in enumerate(tokens):
        if not start.isalnum():
            continue
        for k, word in enumerate(words):
            if word != start:
                continue
            j = 0
            while (
                i + j < len(tokens) and k + j < len(words) and tokens[i + j] == words[k + j] and tokens[i + j].isalnum()
            ):
                j += 1
            if any(w not in FUNCTION for w in words[k : k + j]):
                matches.setdefault(words[k : k + j], []).append((i, i + j - 1))
    return matches


def alternative(text, q, claim):
    h = Input("", "", text, q)
    z = sequence(text)
    # Repeated delimiter between a key and a value is an explicit table.
    # The same rule is used irrespective of the rest of the question.
    for op in DELIMITERS:
        rhs = [z[i + 1] for i, w in enumerate(z[:-1]) if w == op and z[i + 1].isalnum()]
        if len(rhs) == len(set(rhs)) == 2 and claim in rhs:
            return tuple(rhs), float(2)
    a = propose(h, claim)
    return (tuple(a.pair), a.quality) if a.mutual else ((), 0.0)


def personal(history):
    return " ".join(s.strip() for s in re.findall(r"[^.!?]+[.!?]?", history) if not OTHER.search(s.lower()))


@lru_cache(maxsize=40000)
def read(history, q, claim, attributed=True):
    text = personal(history) if attributed else history
    pair, quality = alternative(text, q, claim)
    if len(pair) != 2:
        return None
    z = sequence(text)
    count = Counter(z)
    dist = portions(tuple("," if w in ("and", "while", "when", "but", "whereas") else w for w in z))
    if any(count[k] != 1 for k in pair):
        pos = tuple(i + 1 for i, v in enumerate(z[:-1]) if v in DELIMITERS and z[i + 1] in pair)
        if tuple(z[i] for i in pos) != pair:
            return None
    else:
        pos = tuple(z.index(k) for k in pair)
    assert pos[0] < pos[1]
    paths = []
    for anchor, sites in mentions(z, q).items():
        sites = [(i, j) for i, j in sites if not any(i <= k <= j for k in pos)]
        if not sites:
            continue

        def cost(s):
            return min(abs((dist[s[0]] + dist[s[1]]) * 0.5 - dist[k]) for k in pos)

        site = min(sites, key=cost)
        literal = nearest(dist, site, pos)
        linked = spans(z, pos, sites, dist)
        if linked:
            _, options, distances = linked
            i = min(range(len(options)), key=distances.__getitem__)
            via = options[i]
            d = distances[i]
        else:
            via = literal
            d = cost(site)
        # Prefer multiword matches. Within a length choose the shortest
        # end-point distance, allowing for a repeated intervening token.
        key = (len(anchor), int(linked is not None), -d)
        path = Path(pair, anchor, literal, via, linked is not None, bool(RETRACT.search(text.lower())), quality, d)
        paths.append((key, path))
    return max(paths, key=lambda z: z[0])[1] if paths else None


def print_pilot():
    from .propagate import redact
    from .task import cases

    for split in ("train", "tune", "dev"):
        for alt in (False, True):
            if split == "train" and alt:
                continue
            rows = cases(split, paraphrase=alt)
            data = {}
            for scope in (False, True):
                estimated = []
                miss = Counter()
                example = []
                for row in rows:
                    q = redact(row)
                    p = read(q.history, q.query, q.claim, scope)
                    z = None if p is None else p.choices[p.link ^ int(p.reverse)]
                    estimated.append(z == row["target"])
                    if not estimated[-1]:
                        miss[row["level"], (p is None, None if p is None else p.explicit)] += 1
                        if len(example) < 2 and scope:
                            example.append((q.history, q.query, q.claim, p))
                joint = sum(all(estimated[j : j + 4]) for j in range(0, len(rows), 4))
                data[scope] = (joint, sum(estimated), dict(miss))
                for x in example:
                    print(x)
            print(split, alt, data, flush=True)


if __name__ == "__main__":
    print_pilot()
