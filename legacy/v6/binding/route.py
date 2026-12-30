"""Resolve a requested slot via an optional, unnamed intermediate label.

Inferences take exactly one history and one verification question.
The context of the suggested word proposes a foil. The relative order
of mentions in parallel phrases recovers possible paths through the note.
No entity vocabulary, template index, direct answer or other input is used.
"""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

from .alternative import propose, sequence
from .involution import Input
from .rules import target_slot
from .transfer import observed

PROGRAMS = tuple(product((0, 1), repeat=4))
PUNCT = {".": 16, ",": 9, ";": 11, "?": 16, "!": 16, ":": 8, "'": 0, "’": 0, '"': 0, "“": 0, "”": 0}
STOP = set(
    (
        "i me my we our us a an the and or if but in of on with without will that this these those you he she "
        "one two three it as to was were s is are at by them her him his he has had of for to which had what "
        "they have i yours your mine yours do did from under first last before after"
    ).split()
)
OTHER = re.compile(
    r"\b(?:some(?:one|body) else|neighbou?r\w*|another(?: person's)?|other person|"
    r"friend's|friend’s|colleague's|theirs)\b"
)
RETRACT = re.compile(
    r"\b(?:backward\w*|transpos\w*|revers\w*|interchang\w*|exchang\w*|invert\w*|swap\w*|other way|opposite)\b"
)


@dataclass(frozen=True)
class Map:
    values: tuple
    literal: int
    first: int
    personal: int
    reverse: int
    paths: int
    repeats: int

    def predict(self, rule):
        if not self.values:
            return None
        bridge, own, correction, inverse = rule
        picked = (self.personal if own else self.first) if bridge else self.literal
        return self.values[picked ^ (self.reverse & correction) ^ inverse]


def pair(history, q, x):
    """Handle equality signs as a special case of a repeated delimiter."""
    z = sequence(history)
    terms = [z[i + 1] for i, w in enumerate(z[:-1]) if w == "="]
    if len(terms) == 2 and x in terms and len(set(terms)) == 2:
        return tuple(terms)
    h = Input("", "", history, q)
    p = propose(h, x)
    return tuple(p.pair) if p.mutual else ()


def portions(tokens):
    out = []
    n = 0
    for w in tokens:
        out.append(n)
        n += PUNCT.get(w, 1)
    return out


def role_sites(tokens, role):
    w = sequence(role)
    return [(i, i + len(w) - 1) for i in range(len(tokens) + 1 - len(w)) if tokens[i : i + len(w)] == w]


def sentence(z, k):
    i = k
    j = k
    sep = (".", "!", "?")
    while i > 0 and z[i - 1] not in sep:
        i -= 1
    while j < len(z) and z[j] not in sep:
        j += 1
    return " ".join(z[i:j]).replace(" ' s", "'s").replace(" ’ s", "’s")


def nearest(weight, span, alternatives):
    q = (weight[span[0]] + weight[span[1]]) / 2
    return min(range(len(alternatives)), key=lambda j: abs(q - weight[alternatives[j]]))


def repeating(z, pos, role, dist):
    """For n mentions of a role, seek n+1 mentions of each of two labels.

    Each consecutive pair must contain one instance of each label. The
    block closest to the two proposed values is the matching table. All
    other blocks provide competing names for the queried role.
    """
    count = Counter(z)
    forbid = STOP | {z[k] for k in pos} | {z[k] for i, j in role for k in range(i, j + 1)}
    terms = [w for w in count if w not in forbid and count[w] == len(role) + 1 and w.isalnum()]
    proposals = []
    for first, second in combinations(terms, 2):
        ix = [i for i, x in enumerate(z) if x in (first, second)]
        blocks = list(zip(ix[::2], ix[1::2], strict=True))
        if not all(z[x] != z[y] for x, y in blocks):
            continue
        cost = [sum(abs(dist[j] - dist[k]) for j, k in zip(pos, block, strict=True)) for block in blocks]
        anchor = cost.index(min(cost))
        if cost[anchor] > 18:
            continue
        values = [z[k] for k in blocks[anchor]]
        places = [k for h, block in enumerate(blocks) if h != anchor for k in block]
        assignment = []
        length = 0
        for span in role:
            k = places[nearest(dist, span, places)]
            assignment.append(values.index(z[k]))
            length += abs(dist[k] - 0.5 * (dist[span[0]] + dist[span[1]]))
        if length > 12 * len(role):
            continue
        proposals.append((cost[anchor] + length, assignment))
    return min(proposals, key=lambda p: p[0])[1] if proposals else []


@lru_cache(20000)
def map_turn(history, turn):
    q, x = observed(turn)
    vals = pair(history, q, x)
    unsupported = Map((), 0, 0, 0, 0, 0, 0)
    if len(vals) != 2:
        return unsupported
    z = sequence(history)
    role = role_sites(z, target_slot(q))
    if not role:
        return unsupported
    dist = portions(z)
    assignments = [j + 1 for j, v in enumerate(z[:-1]) if v == "="]
    pos = assignments if tuple(z[j] for j in assignments) == vals else [z.index(k) for k in vals]
    assert pos[0] < pos[1]
    direct = nearest(dist, role[0], pos)
    stages = repeating(z, pos, role, dist)
    own = min(range(len(role)), key=lambda j: bool(OTHER.search(sentence(z, role[j][0]))))
    flip = int(bool(RETRACT.search(history.lower())))
    return Map(
        vals, direct, stages[0] if stages else direct, stages[own] if stages else direct, flip, len(stages), len(role)
    )


def inspect_training():
    from .score_cache import Reader, public, survey

    qs, cells = public()
    x = Reader("base", "episode")
    for i, s, finish, y in survey(4, "base", 27):
        x.read(i, s, finish, lambda y=y: y)
    # This diagnostic only sees the assignment deduced from that one
    # response per covered episode. No latent evaluation field is read.
    counts = Counter()
    mistakes = []
    for q, c in zip(qs, cells, strict=True):
        if c.group not in x.facts:
            continue
        word = c.possible[x.facts[c.group] ^ c.row]
        entry = map_turn(q.history, q.turn)
        answer = entry.predict((1, 1, 1, 0))
        counts[entry.repeats, entry.paths, entry.reverse, answer == word] += 1
        if answer != word and c.group not in [k for k, *_ in mistakes]:
            mistakes.append((c.group, word, q.history, q.turn, entry))
    print("Labeled", len(x.queries), "observed rows", sum(counts.values()), counts)
    for z in mistakes[:3]:
        print(*z)


if __name__ == "__main__":
    inspect_training()
