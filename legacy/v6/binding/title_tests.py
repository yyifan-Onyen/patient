"""Only development examples, random constraint systems and integer counts."""

from itertools import product

import numpy as np

from . import multi_source as d
from . import title_count as c
from . import title_reader as r
from . import title_swap as env
from .freeze import hashof


def solver():
    rng = np.random.default_rng(24272)
    for n in range(2, 11):
        candidates = np.array(list(product([0, 1], repeat=n)))
        for _i in range(40):
            k = int(rng.integers(1, 14))
            x = rng.integers(0, 5, (k, n))
            y = x @ candidates[rng.integers(len(candidates))]
            low = y - rng.integers(-1, 3, k)
            high = low + rng.integers(0, 4, k)
            q = x @ candidates.T
            all_ok = candidates[((low[:, None] <= q) & (q <= high[:, None])).all(0)]
            fit, _ = c.search(x, low, high)
            assert len(fit) == min(2, len(all_ok))
            if len(all_ok) == 1:
                assert np.array_equal(fit, all_ok)
    for n in range(15):
        for j in range(n + 1):
            intent = [False] * (30 - n) + [True] * n
            history = [False] * (30 - j) + [True] * j
            a, h = c.answer(intent, history)
            assert a == (3 if n == 0 else 2 if j / n > 0.5 else 1 if j / n >= 0.25 else 0)
            assert h == (3 if j == 0 else 0)
    print("Independent binary search", 360, "systems", flush=True)


def dev():
    a = d.resources()
    lists = [c.learn(seed) for seed in d.SEEDS]
    print(
        "Inventories",
        [(len(x["keep"]), len(x["words"]), len(x["calendar"]), x["calendar"] == x["keep"]) for x in lists],
    )
    print("Distinct lists", len({tuple(x["keep"]) for x in lists}), hashof(lists))
    s = d.SEEDS[0]
    cast, base = env.sim.profile_map(a, s)
    roster = {p["id"]: p for p in cast}
    rows = []
    labels = []
    for j, k in enumerate(a.ids["dev"]):
        p = roster[k]
        events, original = env.old.one(p, base, base)
        new, pair, slot = env.change(original, 135140 + j)
        if not slot:
            assert original == new
        rows.extend(pair)
        for q in (original, new):
            labels.append(env.old.target(p, events, q))
    output = r.predict(s, rows)
    labels = np.array(labels)[:, c.J]
    sample = [52, 0, 46, 12, 46]
    sample_output = r.predict(s, [rows[i] for i in sample])
    for label, values in output.items():
        assert np.array_equal(np.array(values)[sample], sample_output[label])
        print(label, (values == labels).sum(0))
    print("Independent", len(output), len(rows), "keys", hashof(env.streams()), flush=True)


if __name__ == "__main__":
    solver()
    dev()
