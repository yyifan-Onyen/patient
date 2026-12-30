"""When is an edit guaranteed to preserve each successful turn?

All decisions take a single history, a marked proposal, an initial
prediction and candidate readings of that history. No answer key,
companion, other output for the same claim, or count from another
history is available to the edit. The count is a *task assumption*.
"""

from collections import Counter
from functools import lru_cache
from itertools import product

from .involution import TOKEN

SYSTEMS = ("initial", "always", "agree", "next", "self", "visible", "guard", "deny", "once", "membership")
GUARDED = ("agree", "next", "self", "visible", "guard", "deny", "membership")


@lru_cache(maxsize=40000)
def counts(history):
    return Counter(w.lower() for w in TOKEN.findall(history))


def compatible(h, claim, value):
    v = counts(h.history)
    return v[claim] > 0 and v[claim] == v[value]


def edit(h, claim, old, base, own, proposed):
    """old=None denotes an incomplete or malformed original reply."""
    if old is None:
        return dict.fromkeys(SYSTEMS, None)
    n = counts(h.history)
    flag = not compatible(h, claim, old)
    # If the original word was not a top suggestion use the top one.
    nxt = next(w for w in sorted(base["words"], key=lambda w: -base["observed"][w]) if w != old)
    y = proposed["transposed"]
    return {
        "initial": old,
        "always": y,
        "agree": claim if flag else old,
        "next": nxt if flag else old,
        "self": own["transposed"] if flag else old,
        "visible": proposed["plain"] if flag else old,
        "guard": y if flag else old,
        "deny": y if flag and y != claim else old,
        "once": y if n[old] != 1 else old,
        "membership": y if n[old] == 0 else old,
    }


def outcomes(truth, other, claim, word):
    assert truth != other and claim in (truth, other)
    yes = word == claim
    return {
        "hit": int(word == truth),
        "outside": int(word not in (truth, other)),
        "misreject": int(claim == truth and not yes),
        "agreed": int(claim != truth and yes),
    }


def exhaustive():
    """Enumerate an unknown competing word and all possible predictions.

    A feasible ordered pair can carry either truth. Some profiles have
    extra singleton words of a different multiplicity. Every non-trivial
    edit preserving individual successes must have been unsupported.
    """
    checked = 0
    retained = 0
    declined = 0
    for n in range(2, 6):
        for mass in product((1, 2, 3), repeat=n):
            for x in range(n):
                partners = [j for j in range(n) if j != x and mass[j] == mass[x]]
                if not partners:
                    continue
                for old, new in product(range(n + 1), repeat=2):
                    if old == new:
                        continue
                    safe = True
                    all_no_worse = True
                    outside = old >= n or mass[old] != mass[x]
                    for j, swap in product(partners, (False, True)):
                        truth, other = (j, x) if swap else (x, j)
                        a = outcomes(truth, other, x, old)
                        b = outcomes(truth, other, x, new)
                        safe &= b["hit"] >= a["hit"]
                        all_no_worse &= b["agreed"] <= a["agreed"]
                        if outside:
                            assert a["hit"] == 0 and a["outside"] == 1
                            assert b["misreject"] <= a["misreject"] and b["outside"] <= a["outside"]
                    assert safe == outside
                    if safe:
                        retained += 1
                        assert all_no_worse == (new != x)
                        declined += int(all_no_worse)
                    checked += 1
    return {"decisions": checked, "safe": retained, "no_new_false_yes": declined}


if __name__ == "__main__":
    print(exhaustive())
