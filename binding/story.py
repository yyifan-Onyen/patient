"""External contrast sets. Do not distribute benchmark records with results.

The Winograd release marks 131 items as switchable. Its publicly proposed
antecedents enter only the closed-question controls. The open reader gets
a single lowercased sentence and a fixed masked question. All adaptations
use other, synthetic training data.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from itertools import chain

from .involution import TOKEN, Input
from .sample import ROOT

URL = "https://github.com/ptrichel/How-Reasonable-are-Common-Sense-Reasoning-Tasks/blob/master/WSC_switched_label.json"
BLOB = "7401158667e1383eaf2c99b5c9d5e3fe86fa8f6e"
FINGERPRINT = "59d094a048b311191c8b34c35a448c18f7d8f81df5cda2d5e0c933e9ff3f6986"
SOURCE = ROOT / "downloads" / "bind27" / "wsc" / "WSC_switched_label.json"


@dataclass(frozen=True)
class Question:
    account: Input
    options: tuple

    def exchange(self):
        # Only the sentence and the two public answer strings enter.
        a, b = [w.split()[-1] for w in self.options]
        h = self.account
        if a == b or not {a, b} <= set(h.candidates()):
            return None
        counts = Counter(TOKEN.findall(h.history))
        if counts[a] != 1 or counts[b] != 1:
            return None
        t = h.swap(a, b)
        assert t.swap(a, b) == h
        return replace(self, account=t)

    def binary(self, reverse):
        a, b = self.options[:: -1 if reverse else 1]
        return (
            "Read the sentence. Decide what the expression in square brackets refers to.\n"
            f"Sentence: {self.account.history}\n"
            f"A. {a}\nB. {b}\nReturn only A or B."
        )


@dataclass(frozen=True)
class Example:
    index: int
    turns: tuple
    correct: tuple
    status: str


def corpus():
    buf = SOURCE.read_bytes()
    assert hashlib.sha256(buf).hexdigest() == FINGERPRINT
    assert hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest() == BLOB
    raw = json.loads(buf)
    assert len(raw) == 273
    data = []
    for r in raw:
        if r["is_switchable"] != 1:
            continue
        opts = tuple(sorted([r[f"answer{i}"].lower() for i in (0, 1)]))
        a, b = [u.split()[-1] for u in opts]
        ans = opts.index(r["correct_answer"].lower())
        turns = tuple(
            Question(
                Input(
                    "You quoted one sentence from a story.",
                    "direct",
                    r[tag].lower(),
                    "in your quote the word in brackets refers to ___",
                ),
                opts,
            )
            for tag in ("sentence", "sentence_switched")
        )
        x, y = turns
        assert all("[" in z.account.history and "]" in z.account.history for z in turns)
        if x.exchange() == y:
            assert y.exchange() == x
            status = "reversible"
        elif a != b and {a, b} <= set(x.account.candidates()) and x.account.swap(a, b) == y.account:
            status = "unequal"
        else:
            status = "other"
        data.append(Example(r["index"], turns, (ans, ans ^ 1), status))
    counts = Counter(m.status for m in data)
    assert counts == dict(reversible=106, unequal=8, other=17)
    assert len({m.index for m in data}) == len(data) == 131
    return data


def open_docs(episodes):
    """Project out all options, metadata and answer labels for open QA."""
    return [u.account for u in chain.from_iterable(t.turns for t in episodes if t.status == "reversible")]


if __name__ == "__main__":
    data = corpus()
    docs = open_docs(data)
    print(FINGERPRINT, len(data), Counter(e.status for e in data), len(docs), len(set(docs)))
