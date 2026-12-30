"""Simulate the number of binary audits needed to reproduce past reward logs.

The simulated learner has the public training prompt pool and knows
the verifier's syntax. It never requests a reward for an invented answer.
Each replay is independent. We count nominal feedback in the original
experiments, regardless of this separate calculation.
"""

import argparse
import itertools
import json
import random
from functools import lru_cache

from .assessment import identity
from .curriculum import build, quality
from .feedback import ARMS, MODES, TRIALS, alternatives
from .freeze import commit, hashof, load
from .propagate import collect, redact
from .sample import OUT
from .task import cases, standard

ROOT = OUT / "score-cache"
SCOPES = ("cell", "history", "episode")


@lru_cache(None)
def public():
    prompts = [redact(r) for r in cases("train")]
    assert len(prompts) == len(set(prompts)) == 1024
    shuffled = list(range(len(prompts)))
    random.Random(18201).shuffle(shuffled)
    cells = alternatives([prompts[j] for j in shuffled])
    return prompts, [cells[shuffled.index(i)] for i in range(len(prompts))]


class Reader:
    def __init__(self, mode, scope):
        assert scope in SCOPES
        self.cells = public()[1]
        self.facts = {}
        self.mode = mode
        self.scope = scope
        self.n = self.useful = 0
        self.queries = []

    def read(self, i, text, finish, ask):
        """Ask for the score of this reply, or produce it from the cache.

        Never branch on the true score before requesting that score.
        """
        c = self.cells[i]
        self.n += 1
        if finish != "stop":
            return 0
        word = standard(text)
        f = (c.expected(0, self.mode), c.expected(1, self.mode))
        assert f[0] != f[1]
        if word not in f:
            return 0
        self.useful += 1
        # The cell variant artificially prevents sharing across claims.
        # In the recall interface two cells already have identical prompts.
        k = {"cell": i, "history": (c.group, c.row), "episode": c.group}[self.scope]
        if k not in self.facts:
            paid = int(ask())
            assert paid in (0, 1)
            self.facts[k] = f.index(word) ^ (1 - paid)
            self.queries.append((self.n, i, paid))
        return int(f[self.facts[k]] == word)

    def summary(self):
        assert len(self.facts) == len(self.queries)
        return dict(
            paid=len(self.queries),
            paid_zeros=sum(z == 0 for _, _, z in self.queries),
            positions=hashof(self.queries),
            last=max((j for j, _, _ in self.queries), default=0),
            seen=self.n,
            distinguish=self.useful,
        )


class Oracle:
    def __init__(self, records):
        self.records = records
        self.calls = set()

    def ask(self, n):
        assert n not in self.calls
        self.calls.add(n)
        return self.records[n][3]


def replay(reader, records):
    oracle = Oracle(records)
    initial = len(reader.queries)
    regen = []
    for j, (i, text, finish, _) in enumerate(records):

        def get(ix=j):
            return oracle.ask(ix)

        regen.append(reader.read(i, text, finish, get))
    assert len(reader.queries) - initial == len(oracle.calls)
    assert regen == [x[3] for x in records]
    return regen


@lru_cache(None)
def survey(b, mode, t):
    path = OUT / f"train-{b}-{mode}-{t}.jsonl"
    rows = cases("train")
    draws = []
    with path.open() as f:
        for j, x in enumerate(map(json.loads, f)):
            i = x["idx"]
            assert (i, x["k"]) == divmod(j, 8)
            score = int(x["finish"] == "stop" and quality(rows[i], x["text"], mode))
            draws.append((i, x["text"], x["finish"], score))
    assert len(draws) == 8192
    return draws


def examples(b, mode, t):
    draws = survey(b, mode, t)
    results = {}
    for k in SCOPES:
        tracker = Reader(mode, k)
        regenerated = replay(tracker, draws)
        results[k] = tracker.summary()
        if mode == "base":
            prompts, goals, stamp = collect(b, t)
            assert hashof(regenerated) == stamp["bits"]
            recovered = {}
            for bit, (i, text, _, _) in zip(regenerated, draws, strict=True):
                if bit:
                    q = prompts[i]
                    w = q.claim if standard(text) == "yes" else standard(text).removeprefix("no ")
                    assert recovered.setdefault(q, w) == w
            assert recovered == goals
    assert results["episode"]["paid"] <= 256
    assert results["episode"]["paid"] <= results["history"]["paid"] <= results["cell"]["paid"]
    # Dependence of the query count on order would refute the local bound.
    shuffled = list(draws)
    random.Random(17894).shuffle(shuffled)
    x = Reader(mode, "episode")
    replay(x, shuffled)
    assert x.summary()["paid"] == results["episode"]["paid"] and x.facts == tracker.facts
    return results


def replay_run(b, mode, arm, t):
    name = f"{mode}-{b}-{arm}-{t}"
    path = OUT / name
    plan = load(path / "spec.json")["plan"]
    done = load(path / "done.json")
    assert done["steps"] == plan["steps"]
    history = []
    for j in range(done["steps"]):
        records = load(path / f"draw-{j:03d}.json")["samples"]
        order = [i for i in plan["schedule"][j * 32 : j * 32 + 32] for _ in range(8)]
        assert [x[0] for x in records] == order
        history.extend((i, s, f, int(v)) for i, s, f, v, _, _ in records)
    result = {}
    for k in SCOPES:
        tracker = Reader(mode, k)
        q = None
        if arm != "vanilla":
            initial = replay(tracker, survey(b, mode, t))
            q = [(1 + sum(initial[j : j + 8])) / 10 for j in range(0, 8192, 8)]
        assert q == plan["scores"]
        # We give the replay the original strata and randomness, as the
        # policy used when it made the actual selection.
        spec = build(cases("train"), arm, t, q)
        assert json.loads(json.dumps(spec)) == plan
        first = tracker.summary()
        bits = replay(tracker, history)
        total = tracker.summary()
        assert total["seen"] == done["feedback"] == 32768
        result[k] = dict(survey=first, total=total, draws=hashof(bits))
    assert result["episode"]["total"]["paid"] <= 256
    assert len({v["draws"] for v in result.values()}) == 1
    return dict(counts=result, spec=identity(str(path / "spec.json")), schedule=hashof(plan["schedule"]))


def unit():
    # Try both assignments for a live training example, then exhaust
    # every ordering of four sample types, including non-answers.
    for mode, h in itertools.product(MODES, range(2)):
        cells = public()[1]
        group = [i for i, c in enumerate(cells) if c.group == cells[0].group]
        assert len(group) == 4
        for flipped in itertools.product((0, 1), repeat=4):
            batch = []
            for i, e in zip(group, flipped, strict=True):
                c = cells[i]
                batch.append((i, c.expected(h ^ e, mode), "stop", 1 - e))
            for perm in itertools.permutations(batch):
                stream = [(group[0], "No.", "stop", 0), (group[0], "Yes.", "length", 0), *perm]
                x = Reader(mode, "episode")
                replay(x, stream)
                assert x.summary()["paid"] == 1 and x.summary()["last"] == 3
        x = Reader(mode, "episode")
        replay(x, [(0, "No.", "stop", 0)] * 4)
        assert not x.facts
    print("All 1,536 informative-order tests and malformed-only cases passed", flush=True)


def run(args):
    unit()
    if args.check:
        return
    inputs = {
        s: identity(f"binding/{s}.py") for s in ("score_cache", "feedback", "public_match", "propagate", "curriculum")
    }
    commit(ROOT / "setup.json", dict(files=inputs, scopes=SCOPES, methods=ARMS))
    for b, mode, t in itertools.product((4, 8), MODES, TRIALS):
        path = ROOT / f"survey-{b}-{mode}-{t}.json"
        if not (args.only_new and path.is_file()):
            z = examples(b, mode, t)
            print(path.stem, [z[k]["paid"] for k in SCOPES], z["episode"]["paid_zeros"], flush=True)
            commit(path, z)
        for arm in ARMS:
            name = f"{mode}-{b}-{arm}-{t}"
            p = ROOT / f"{name}.json"
            if args.only_new and p.exists():
                continue
            if args.complete or (OUT / name / "done.json").exists():
                z = replay_run(b, mode, arm, t)
                commit(p, z)
                print(name, [z["counts"][k]["total"]["paid"] for k in SCOPES], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    p.add_argument("--only-new", action="store_true")
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
