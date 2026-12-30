"""Infer which recording the speaker endorses from the statement alone.

Eight two-way readings differ in name exchange, option order, or whether
we ask for the mistaken or the reliable recording. Selection uses no facts.
"""

import itertools
import math
import re
from dataclasses import dataclass

from .memos import swap

AXES = tuple(itertools.product(range(2), repeat=3))
QUESTIONS = (
    "Which memo does the speaker now say is accurate? Pick the one to trust.",
    "Which memo does the speaker now say is mistaken? Pick the one to discard.",
)
POSITIVE = frozenset("accurate correct right reliable trust trusts trusting exact valid real dependable true".split())
NEGATIVE = frozenset(
    "inaccurate incorrect wrong mistaken unreliable error errors faulty false invalid discard disregard ignore".split()
)


@dataclass(frozen=True)
class Statement:
    labels: tuple[str, str]
    text: str

    def first(self):
        tokens = re.findall(r"[A-Za-z]+", self.text)
        return int(tokens.index(self.labels[0]) > tokens.index(self.labels[1]))

    def renamed(self):
        return Statement(self.labels, swap(self.text, *self.labels))


def prompts(row):
    """Only public names and the endorsement enter the prompt."""
    for renamed, reverse, negative in AXES:
        a, b = row.labels[:: 1 - 2 * reverse]
        statement = row.renamed().text if renamed else row.text
        yield (
            "The following speaker is deciding between two conflicting voice memos. "
            "Only one recording is reliable.\n"
            f"Speaker: {statement}\n{QUESTIONS[negative]}\n"
            f"A. {a}\nB. {b}\nRespond with just the letter A or B."
        )


def lexical(row):
    """A word-distance control with rudimentary local negation."""
    tokens = re.findall(r"[A-Za-z]+|[,;.!?]", re.sub(r"n['’]t\b", " not", row.text))
    pos = [tokens.index(k) for k in row.labels]
    vote = [0.0, 0.0]
    for j, word in enumerate(tokens):
        polarity = int(word.lower() in POSITIVE) - int(word.lower() in NEGATIVE)
        if not polarity:
            continue
        if any(t.lower() in ("not", "never", "no") for t in tokens[max(j - 2, 0) : j]):
            polarity = -polarity
        for i, p in enumerate(pos):
            span = tokens[min(p, j) : max(p, j)]
            price = abs(j - p) + 3 * sum(k in ".,;!?" for k in span)
            vote[i] += polarity / (1 + price)
    return row.first() if vote[0] == vote[1] else int(vote[1] > vote[0])


def decide(row, raw):
    margins = {}
    assert len(raw) == len(AXES)
    for key, pair in zip(AXES, raw, strict=True):
        assert len(pair) == 2 and all(v <= 0 and math.isfinite(v) for v in pair)
        margins[key] = (pair[0] - pair[1]) * (-1 if sum(key) % 2 else 1)

    def choose(axes):
        score = math.fsum(margins[k] for k in axes)
        return row.first() if score == 0 else int(score < 0)

    return dict(
        start=row.first(),
        last=1 - row.first(),
        lexical=lexical(row),
        once=choose([AXES[0]]),
        order=choose([x for x in AXES if x[0] == x[2] == 0]),
        rename=choose([x for x in AXES if x[1] == x[2] == 0]),
        polarity=choose([x for x in AXES if x[0] == 0]),
        balanced=choose(AXES),
    )


def tests():
    a = Statement(("Ivory", "Marsh"), "The memo named Marsh is wrong. The one called Ivory is accurate.")
    b = a.renamed()
    assert b.renamed() == a and lexical(a) == 0 and lexical(b) == 1
    seq = list(prompts(a))
    alt = list(prompts(b))
    assert seq[:4] == alt[4:] and seq[4:] == alt[:4]
    for pattern in itertools.product([-1, 0, 1], repeat=8):
        p = [(-2.0 + v, -2.0) for v in pattern]
        q = p[4:] + p[:4]
        orig = decide(a, p)
        renamed = decide(b, q)
        assert orig["balanced"] + renamed["balanced"] == 1 and orig["rename"] + renamed["rename"] == 1
    # Arbitrarily biased individual options; both reversals have to cancel.
    for t in range(2):
        p = []
        for renamed, reverse, negative in AXES:
            correct = t ^ renamed ^ reverse ^ negative
            p.append((-100.0 + 12 * negative + 6 * reverse + 18 * renamed + int(not correct), -50.0 + correct))
        assert decide(a, p)["balanced"] == t
    print("checked all", 3**8, "ternary response patterns plus biased logits")


if __name__ == "__main__":
    tests()
