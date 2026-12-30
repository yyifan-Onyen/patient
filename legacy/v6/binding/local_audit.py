"""Per-response support audit, development only."""

from collections import Counter
from functools import lru_cache
from statistics import mean

from . import realign
from .involution import TOKEN
from .results import material
from .transpose import CONDITIONS, methods


@lru_cache(50000)
def permits(h, v, candidate):
    if v == candidate:
        return True
    terms = h.candidates()
    n = Counter(w.lower() for w in TOKEN.findall(h.history))
    return v in terms and candidate in terms and n[v] == n[candidate] and h.swap(v, candidate).swap(v, candidate) == h


def predictions(b, m, c):
    data, new, selectors, docs, words = realign.verify("dev", b, m, c)
    rows = material("dev", c)
    guesses = {}
    for i, (h, x, sel, r) in enumerate(zip(docs, words, selectors, rows, strict=True)):
        base = data["rows"][i // 2]
        z = base["plain"]
        assert permits(h, x, r["target"])
        proposal = base if sel["statement"] == -1 else new["rows"][sel["statement"]]
        y = proposal["transposed"]
        w = base["transposed"]
        options = {
            "old": z,
            "edit": w,
            "eligible": z if permits(h, x, z) else y,
            "statement": y,
            "preserve-confirmation": z if x == z else y,
        }
        for label, value in options.items():
            guesses.setdefault(label, []).append(int(value == r["target"]))
    gain = Counter()
    result = {}
    for label, vals in guesses.items():
        groups = [all(vals[j : j + 4]) for j in range(0, len(vals), 4)]
        result[label] = (sum(vals), sum(groups))
        gain[label] = mean(groups)
        if label == "eligible":
            assert all(t >= a for t, a in zip(vals, guesses["old"], strict=True))
    print(m, c, *result.values())


if __name__ == "__main__":
    for b in (4, 8):
        for m in methods(b)[:4]:
            for c in CONDITIONS:
                if realign.path("dev", b, m, c).is_file():
                    predictions(b, m, c)
