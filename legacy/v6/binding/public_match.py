"""Audit grouping keys available to a collector with a pool of public inputs.

No prediction about statement truth or any reference value is made here.
"""

import argparse
import itertools
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .assessment import TRIALS, identity
from .curriculum import priors
from .freeze import commit, hashof, load
from .results import material
from .sample import OUT, seed
from .task import cases
from .transfer import observed, quoted

ROOT = OUT / "public-match"


@dataclass(frozen=True)
class Prompt:
    background: str
    style: str
    history: str
    question: str

    def group_key(self, field):
        tokens = tuple(sorted(re.findall("[a-z0-9]+", self.history.lower())))
        extra = {
            "none": (),
            "background": (self.background,),
            "style": (self.style,),
            "full": (self.background, self.style),
        }[field]
        return self.question, tokens, extra


def partition(prompts, field):
    index = defaultdict(set)
    for i, text in enumerate(prompts):
        index[text.group_key(field)].add(i)
    return list(map(frozenset, index.values()))


def describe(rows, cond):
    # Erase source IDs, the training stratum, the proposed answer, its
    # correctness and original row order before attempting reconstruction.
    mask = quoted if cond in ("prose", "dialogue") else observed
    order = list(range(len(rows)))
    random.Random(6723).shuffle(order)
    turns = [Prompt(r["life"], r["style"], r["history"], mask(r["turn"])[0]) for r in rows]
    batch = [turns[i] for i in order]
    true = defaultdict(set)
    for i, r in enumerate(rows):
        true[r["group"]].add(i)
    expected = set(map(frozenset, true.values()))
    assert all(len(g) == 4 for g in expected)
    stats = {}
    for field in ("none", "style", "background", "full"):
        proposed = partition(batch, field)
        found = {frozenset(order[k] for k in g) for g in proposed}
        assert found == set(partition(turns, field))
        counts = Counter(map(len, found))
        exact = len(found & expected)
        stats[field] = dict(
            groups=len(expected), found=len(found), exact=exact, lengths={str(k): v for k, v in counts.items()}
        )
    assert expected == found
    links = {}
    for g in found:
        for i in g:
            links[i] = sorted(g - {i})
            a = [k for k in g if turns[i].history == turns[k].history]
            assert len(a) == 2
            assert len({rows[k]["turn"] for k in a}) == 2
            assert len({rows[k]["turn"] for k in g}) == 2
    return stats, links


def schedule(rows, weights, t):
    bins = defaultdict(list)
    for idx, r in enumerate(rows):
        # Reuse the original, preassigned training strata. They do not
        # enter reconstruction of the co-occurrence weights.
        bins[r["rel"], r["cell"]].append(idx)
    assert len(bins) == 16 and all(len(x) == 64 for x in bins.values())
    rolls = random.Random(seed("priority", t))
    baseline = random.Random(seed("shared", t))
    sequence = []
    for _ in range(96):
        sequence += [baseline.choice(bins[s]) for s in sorted(bins)]
        sequence += [rolls.choices(bins[s], weights=[weights[j] for j in bins[s]])[0] for s in sorted(bins)]
    return sequence


def replicate(rows, graph, b, mode, t, check):
    q = priors(rows, b, t, mode)
    w = [(1 - p) * math.prod(q[j] for j in graph[i]) for i, p in enumerate(q)]
    reverse = [(1 - p) * math.prod(q[j] for j in reversed(graph[i])) for i, p in enumerate(q)]
    assert max(abs(a - b) for a, b in zip(w, reverse, strict=True)) < 1.0e-14
    sequence = schedule(rows, w, t)
    assert sequence == schedule(rows, reverse, t)
    assert len(sequence) == 3072
    record = dict(
        size=b,
        policy=mode,
        seed=t,
        n=len(w),
        cells=hashof(w),
        schedule=hashof(sequence),
        survey=identity(str(OUT / f"train-{b}-{mode}-{t}.jsonl")),
    )
    fname = OUT / f"{mode}-{b}-paired-{t}" / "spec.json"
    if check or fname.is_file():
        plan = load(fname)["plan"]
        assert q == plan["scores"]
        assert [plan["weights"][str(k)] for k in range(len(q))] == w
        assert plan["schedule"] == sequence
        print("Verified", b, mode, t, len(q), len(sequence), flush=True)
        commit(ROOT / f"match-{b}-{mode}-{t}.json", dict(record=hashof(record), spec=identity(str(fname))))
    commit(ROOT / f"plan-{b}-{mode}-{t}.json", record)


def run(check):
    code = {s: identity(f"binding/{s}.py") for s in ("curriculum", "public_match", "task", "transfer", "results")}
    table = {}
    for split in ("train", "tune", "dev", "test"):
        conditions = ("main",) if split in ("train", "tune") else ("main", "paraphrase", "dialogue", "prose")
        for c in conditions:
            rows = cases(split) if c == "main" else material(split, c)
            stats, links = describe(rows, c)
            print(split, c, stats["full"]["groups"], *(v["exact"] for v in stats.values()), flush=True)
            table[split + "-" + c] = dict(counts=stats, digest=hashof(links))
            if split == "train":
                for b, mode, t in itertools.product((4, 8), ("base", "recall"), TRIALS):
                    replicate(rows, links, b, mode, t, check)
    commit(ROOT / "conditions.json", dict(groups=table, implementation=code))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    run(p.parse_args().complete)
