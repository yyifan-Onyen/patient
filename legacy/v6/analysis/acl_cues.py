"""Post-hoc checks for exact overlap and lexical cues in the synthetic clinician lines."""

import json
import math
import re
from collections import Counter
from itertools import combinations
from statistics import mean

from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import write_json
from patientrsi.evaluate import design
from patientrsi.protocol import ROOT, SEEDS, schedule

from .rephrasing import match


def words(s):
    return tuple(re.findall("[a-z0-9]+", s.lower()))


def card_key(card):
    return json.dumps({k: v for k, v in card.items() if k not in ("patient_id", "split")}, sort_keys=True)


def weights(rows):
    """Log likelihood ratio, ignoring out-of-vocabulary tokens on both sides."""
    a, b = (Counter(w for r in rows for w in words(r["line_" + s])) for s in "ab")
    vocab = a.keys() | b.keys()
    size = len(vocab)
    normalization = math.log((b.total() + size) / (a.total() + size))
    return {w: math.log((a[w] + 1) / (b[w] + 1)) + normalization for w in vocab}


def order(a, b, w):
    # Score the *difference* in word counts to preserve exact ties under reordering.
    counts = Counter(words(a))
    counts.subtract(words(b))
    diff = math.fsum(n * w.get(t, 0) for t, n in counts.items())
    return 0.5 if abs(diff) < 1e-12 else float(diff > 0)


def accuracy(a, b, w):
    # Each prediction is made independently. The two classes are equally frequent.
    return (order(a, "", w) + order("", b, w)) / 2


def diagnostics(seed):
    cards, train = schedule(seed)
    dev, core = design("dev", "core")
    test, held = design("test", "core")
    for left, right in combinations([cards, dev, test], 2):
        assert not left.keys() & right.keys()
        assert not set(map(card_key, left.values())) & set(map(card_key, right.values()))
    seen = {words(it["line_" + s]) for it in train for s in "ab"}
    overlap = Counter(
        it["family"] for it in held if it["family"] != NULL for s in "ab" if words(it["line_" + s]) in seen
    )
    groups = match(core + design("dev", "slots")[1])
    assert len(groups) == len(dev) * len(FAMILIES)
    pooled = weights([r for r in train if r["family"] != NULL])
    results = {}
    for f in FAMILIES:
        model = weights([r for r in train if r["family"] == f])
        subset = [g for g in groups if g[0]["family"] == f]
        assert len(subset) == len(dev)
        results[f] = dict(
            original=mean(order(item["line_a"], item["line_b"], model) for item, _, _ in subset),
            reworded=mean(order(a["line_b"], b["line_b"], model) for _, a, b in subset),
            single=mean(accuracy(item["line_a"], item["line_b"], pooled) for item, _, _ in subset),
            single_reworded=mean(accuracy(a["line_b"], b["line_b"], pooled) for _, a, b in subset),
        )
    return dict(seed=seed, distinct=len(seen), overlap=overlap, dev=results)


if __name__ == "__main__":
    data = [diagnostics(seed) for seed in SEEDS]
    print("Repeated test clinician lines", [d["overlap"] for d in data])
    for key in ("original", "reworded", "single", "single_reworded"):
        rates = [mean(d["dev"][f][key] for d in data) for f in FAMILIES]
        print(key, [round(x * 100, 2) for x in rates], "macro", round(mean(rates) * 100, 2))
    write_json(ROOT / "summary/clinician-cues.json", data)
