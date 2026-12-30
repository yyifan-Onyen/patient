"""All system decisions depend on a single public turn and its recorded scores."""

import itertools
from collections import Counter

from . import memo_read as read
from . import memos as m

GENERAL = (
    "a an the i my mine me we your you their he she her his on to in at for by and with of as after "
    "then was were did that this there they just had is it being spent time left so while sticker"
)
SKIP = set(GENERAL.split())
BANK = frozenset(v for group in m.BANK.values() for v in group[0].split())
SLOTS = frozenset(v.lower() for group in m.BANK.values() for v in group[1].split())
LOCAL = ("plain", "transposed", *read.DETAIL, "near", "lexicon")
WHOLE = ("joint", "reverse", "swap", "swap-reverse", "vote")
KEY = "balanced/protected"
CONTRASTS = (
    "joint",
    "vote",
    "balanced/plain",
    "balanced/transposed",
    "balanced/independent",
    "balanced/distinct",
    "balanced/first_pair",
    "balanced/exact",
    "once/protected",
    "lexical/protected",
)
MEASURES = ("authored", "both-orders")
VARIANTS = tuple(f"{t}/{k}" for t, k in itertools.product(read.TRUST, LOCAL)) + WHOLE
assert KEY in VARIANTS and set(CONTRASTS) < set(VARIANTS)


def near(note, pool, names=False):
    text = m.wordlist(note.history)
    spans = m.wordlist(note.query)
    terms = [w for w in spans if w in text and w not in SKIP]
    left = note.query.partition("___")[0]
    reverse = not bool(set(terms) & set(m.wordlist(left)))
    words = [w for w in pool if w not in SKIP] or list(pool)
    if names:
        # An intentionally advantaged comparison using the generator's
        # full vocabulary of roles and values. It never receives a group ID.
        terms = [w for w in spans if w in text and w in SLOTS] or terms
        values = [w for w in text if w in BANK and w in pool]
        roles = [w for w in text if w in SLOTS]
        if terms and len(roles) == len(values) == 3 and terms[-1] in roles:
            return values[roles.index(terms[-1])]
        words = values or words
    focus = text.index(terms[-1]) if terms else 0

    def cost(w):
        i = text.index(w)
        price = abs(i - focus) + 2 * int((i < focus) != reverse)
        return price, i

    return min(words, key=cost)


def decide(public, reads):
    """Return one word per configuration. No branch inspects a proposed answer."""
    assert set(reads) == set(read.STAGES)
    labels = reads["status"]
    notes = read.public(public, "find")
    answers = reads["ordinary"] | reads["find"]
    for key in ("near", "lexicon"):
        answers[key] = [near(d, notes.pool(), key == "lexicon") for d in notes.both()]
    assert set(answers) == set(LOCAL)
    answers = {k: tuple(v) for k, v in answers.items()}
    preds = {f"{t}/{k}": v[s] for t, s in labels.items() for k, v in answers.items()}
    full = reads["full"]
    words = full["plain"] + full["transposed"]
    assert len(words) == 4
    preds.update(dict(zip(WHOLE[:-1], words, strict=True)))
    counts = Counter(words)
    preds["vote"] = max(words, key=counts.__getitem__)
    assert set(preds) == set(VARIANTS)
    assert all(x in public.joint().candidates() for x in preds.values())
    return preds, labels, answers
