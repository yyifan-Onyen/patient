"""Independent finite checks for memo scoring, preservation, and the input boundary."""

import itertools
import math
from collections import Counter
from dataclasses import replace

from . import memo_read as q
from . import memo_search as s
from . import memos as m


class Fake:
    """Character-level trie, many exact ties, and a content-dependent score table."""

    def __init__(self):
        self.tok = self
        self.cost = Counter()

    def apply_chat_template(self, msg, **_options):
        return msg[0]["content"] + "\n"

    def encode(self, text, space=False, **_options):
        seq = list(map(ord, (" " if space else "") + text))
        return seq if "add_special_tokens" in _options else tuple(seq)

    def score(self, seq, v):
        return float(-((sum(seq) * 111 + len(seq) * 7 + v**2) % 7))

    def logps(self, texts, targets):
        self.cost.update(inputs=len(texts), tokens=sum(map(len, texts)))
        return [{w: self.score(k, w) for w in opts} for k, opts in zip(texts, targets, strict=True)]


def checks():
    samples = []
    for d in m.designs("dev")[::20]:
        rows = [v["public"] for v in list(m.block(d, m.literal(d)))[::2]]
        original = rows[0]
        assert q.public(original, "find") == q.public(rows[1], "find")
        assert q.public(original, "status") == q.public(rows[2], "status")
        assert q.public(original, "ordinary") == q.public(replace(original, labels=("Bay", "Sky")), "ordinary")
        samples.extend(rows)
    reader = Fake()
    tests = 0
    for stage in q.STAGES:
        items = [q.public(x, stage) for x in samples]
        for view in ("word",) if stage == "status" else ("word", "copy", "stem"):
            out, stats = q.apply(reader, stage, items, view)
            assert stats["elapsed"] > 0
            flip, _ = q.apply(reader, stage, list(reversed(items)), view)
            assert out == flip[::-1]
            for x, y in zip(items, out, strict=True):
                again, _ = q.apply(reader, stage, [x], view)
                assert again == [y]
                tests += 1
                if stage == "find":
                    a = y["search"]
                    for note, z in zip(x.both(), a["original"], strict=True):
                        prompt, space = q.local.prompt(reader.tok, note, view)
                        for word, value in z.items():
                            prefix = prompt[:]
                            total = 0
                            for c in reader.encode(word, space):
                                total += reader.score(prefix, c)
                                prefix.append(c)
                            assert total == value
    print("batch, independent and reversed checks", tests)


def local(words, other, original, exchanged):
    """Compute the complete two orientation scores without using the fast oracle."""
    first = s.upper(words, original)[0].pair
    mirror = s.upper(other, exchanged)[0].pair
    direct = tuple(max(words, key=t.__getitem__) for t in original)
    pair = max((first, first[::-1]), key=lambda p: original[0][p[0]] + original[1][p[1]])
    x, y = first
    a, b = original
    c, d = exchanged
    primary = math.fsum([a[x], b[y], c[y], d[x]])
    secondary = math.fsum([a[y], b[x], c[x], d[y]])
    orient = (x, y) if primary >= secondary else (y, x)
    keep = orient if set(first) == set(mirror) else None
    return direct, pair, orient, keep


def exhaustive():
    names = ("a", "b", "c")
    seq = list(itertools.product((0, -1), repeat=6))
    count = Counter()
    for i, j in itertools.product(seq, repeat=2):
        one, two = [(dict(zip(names, x[:3], strict=True)), dict(zip(names, x[3:], strict=True))) for x in (i, j)]
        for w in itertools.permutations(names):
            # Exchange the two true word positions, including nonadjacent positions.
            changed = tuple({"a": "b", "b": "a", "c": "c"}[k] for k in w)
            r = local(w, changed, one, two)
            v = local(changed, w, two, one)
            for sign in (1, -1):
                truth = names[:2][::sign]
                success = [a == truth and b == truth[::-1] for a, b in zip(r, v, strict=True)]
                assert sorted(success) == success
                count[tuple(map(int, success))] += 1
    assert sum(count.values()) == 49152 and count[(1, 1, 1, 1)] > 0
    print("all ordered cases", count)


def abnormal_case():
    a = "I set a cup next to the red TV and the blue iPad."
    b = "By the red TV was a blue cup and a large iPad."
    one = m.Public(("A", "B"), (a, b), "A is wrong, B is right.", "you had a ___ cup")
    notes = q.public(one, "find")
    words = notes.pool()
    assert set(words) >= {"blue", "red"} and set(words).isdisjoint({"ipad", "tv"})
    for x, z in itertools.combinations(words, 2):
        assert notes.swap(x, z).swap(x, z) == notes


if __name__ == "__main__":
    tests = (abnormal_case, checks, exhaustive)
    for fn in tests:
        fn()
