"""Visible-text baselines for single-word recovery outside a note grammar.

All scores below are deterministic. The aligner receives the masked statement
and the account. In the proposal-only control, its candidate set is restricted
to the reader's own words. A separate diagnostic receives the reference pair.
"""

import math
from collections import Counter
from functools import lru_cache

from .involution import TOKEN, visible
from .results import material


def normalize(w):
    # Change the addressee of a summary to the first-person speaker.
    return {"you": "i", "your": "my", "yours": "mine", "yourself": "myself"}.get(w, w)


def words(s):
    return [w.lower() for w in TOKEN.findall(s)]


def side_weights(question, tokens):
    """Monotone alignment starting at the blank. Costs increase with jumps."""
    q = question[:14]
    t = tokens[:19]
    if not (q and t):
        return 0.0
    prev = [0.0] * (len(t) + 1)
    for i, x in enumerate(q):
        row = [0.0]
        for j, y in enumerate(t):
            gain = (1.0 + 1.0 / (i + 1)) * math.exp(-abs(i - j) * 0.72 - (i + j) * 0.095)
            match = prev[j] + (gain if x == y else 0.0)
            row.append(max(match, prev[j + 1], row[-1]))
        prev = row
    return prev[-1]


def contexts(text):
    q0, _, q1 = text.query.partition("___")
    before = list(map(normalize, words(q0)[::-1]))
    after = list(map(normalize, words(q1)))
    return before, after


@lru_cache(maxsize=20000)
def evidence(text):
    """Rank every visible content position, including repeated occurrences."""
    before, after = contexts(text)
    usable = set(text.candidates())
    history = words(text.history)
    scores = Counter()
    for i, w in enumerate(history):
        if w not in usable:
            continue
        # Evaluate both possible skips in pronoun changes like 'you checked'
        # or 'your friend checked' by matching their left and right contexts.
        left = history[:i][::-1]
        right = history[i + 1 :]
        value = side_weights(before, left) + side_weights(after, right)
        scores[w] = max(scores[w], value)
    assert usable == set(scores)
    return scores


def rankings(text, terms=None):
    """Tie break in order of first mention, independent of query order."""
    pool = [w for w in text.candidates() if terms is None or w in terms]
    assert len(pool) >= 2
    return sorted(pool, key=evidence(text).__getitem__, reverse=True)


def statistics(rows, answers):
    data = rows[::2]
    assert len(data) == len(answers) and len(data) % 2 == 0
    success = [r["target"] == w for r, w in zip(data, answers, strict=True)]
    return dict(
        recovery=sum(success) / len(data),
        joint=sum(a * b for a, b in zip(success[::2], success[1::2], strict=True)) * 2 / len(data),
    )


def investigate(part, condition):
    rows = material(part, condition)
    texts = [visible(r, condition) for r in rows[::2]]
    a = [rankings(t)[0] for t in texts]
    b = [rankings(t, r["choices"])[0] for t, r in zip(texts, rows[::2], strict=True)]
    return dict(alignment=statistics(rows, a), privileged=statistics(rows, b))


if __name__ == "__main__":
    for c in ("main", "paraphrase", "dialogue", "prose"):
        print(c, investigate("dev", c), flush=True)
