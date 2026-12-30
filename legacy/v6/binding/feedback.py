"""Recoverable labels and reward variation are different observables.

Offline audit. The collector receives only public prompts, model outputs and
their actual scores. For a recall audit the collector retains the original
unmasked requests. Neither this inference nor its labels enter the trainer.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from .assessment import TRIALS, identity
from .curriculum import quality
from .freeze import commit, hashof, load
from .propagate import redact
from .public_match import Prompt, partition
from .sample import OUT
from .task import cases, standard, user

ROOT = OUT / "feedback"
ARMS = ("paired", "shuffle", "uniform", "vanilla")
MODES = ("base", "recall")


@dataclass(frozen=True)
class Alternatives:
    group: int
    row: int
    claim: str
    possible: tuple[str, str]

    def expected(self, h, mode):
        value = self.possible[self.row ^ h]
        if mode == "recall":
            return value
        assert mode == "base"
        return "yes" if self.claim == value else "no " + value

    def infer(self, text, stop, score, mode):
        w = standard(text)
        likelihood = [int(stop and w == self.expected(h, mode)) for h in (0, 1)]
        assert score in (0, 1) and score in likelihood and sum(likelihood) <= 1
        if likelihood == [0, 0]:
            return None
        return likelihood.index(score)


def alternatives(public):
    items = [Prompt(q.life, q.style, q.history, q.query) for q in public]
    result = [None] * len(items)
    for j, g in enumerate(sorted(partition(items, "full"), key=min)):
        histories = sorted({public[k].history for k in g})
        claims = sorted({public[k].claim for k in g})
        assert len(g) == 4 and len(claims) == len(histories) == 2
        assert {(public[k].history, public[k].claim) for k in g} == set(itertools.product(histories, claims))
        for k in g:
            result[k] = Alternatives(j, histories.index(public[k].history), public[k].claim, tuple(claims))
    return result


@lru_cache(None)
def training():
    rows = cases("train")
    p = [redact(r) for r in rows]
    order = list(range(len(p)))
    random.Random(1504).shuffle(order)
    a = alternatives([p[j] for j in order])
    cells = [a[order.index(i)] for i in range(len(rows))]
    check = alternatives(p)
    truth = {}
    for k, (r, c) in enumerate(zip(rows, cells, strict=True)):
        assert (c.row, c.claim, c.possible) == (check[k].row, check[k].claim, check[k].possible)
        h = c.possible.index(r["target"]) ^ c.row
        assert truth.setdefault(c.group, h) == h
        for m in MODES:
            assert user(r, m) == user(asdict(p[k]), m)
            for state in (0, 1):
                s = c.expected(state, m)
                assert int(h == state) == quality(r, s, m)
                for bit in (0, 1):
                    assert c.infer(s, True, bit, m) == (state ^ (1 - bit))
                assert c.infer(s, False, 0, m) is None
            assert c.infer("No.", True, 0, m) is None
            assert c.infer("Yes. No.", True, 0, m) is None
    assert len(truth) == 256
    return rows, cells, truth


class Ledger:
    def __init__(self):
        self.count = Counter()
        self.cells = Counter()
        self.groups = Counter()
        self.orientation = {}
        self.zero_steps = 0
        self.first = None

    def add(self, cells, i, samples, mode):
        c = cells[i]
        bits = []
        disc = set()
        for text, stop, bit in samples:
            val = c.infer(text, stop, bit, mode)
            if val is not None:
                assert self.orientation.setdefault(c.group, val) == val
                disc.add(bit)
                if self.first is None and len(self.orientation) == 256:
                    self.first = self.count["responses"] + 1
            self.count["responses"] += 1
            self.count["informative"] += int(val is not None)
            self.count["positive"] += int(bit)
            bits.append(bit)
        flags = dict(
            any=True,
            known=bool(disc),
            accepted=1 in disc,
            negative=0 in disc,
            mixed=len(set(bits)) > 1,
            uniform_yes=all(bits),
            uniform_zero=not any(bits),
            informative_flat=bool(disc) and len(set(bits)) == 1,
            informative_zero=bool(disc) and not any(bits),
        )
        for key, f in flags.items():
            if f:
                self.count["b_" + key] += 1
                self.cells[key, i] += 1
                self.groups[key, c.group] += 1
        return int(flags["mixed"])

    def summary(self, truth):
        data = dict(
            n=self.count["responses"], first=self.first, known=len(self.orientation), flat_steps=self.zero_steps
        )
        for view, prefix in ((self.cells, "c_"), (self.groups, "g_")):
            for k in ("any", "accepted", "negative", "known", "mixed", "informative_zero"):
                data[prefix + k] = sum(u == k for u, _ in view)
        assert data["g_known"] == data["known"] >= data["g_accepted"] >= data["g_mixed"]
        assert all(truth[g] == h for g, h in self.orientation.items())
        assert self.count["b_mixed"] + self.count["b_informative_flat"] == self.count["b_known"]
        for k in ("b_any", "b_mixed", "b_informative_zero", "b_informative_flat", "b_known", "informative", "positive"):
            data[k] = self.count[k]
        return data


def survey(b, mode, t, k):
    rows, cells, truth = training()
    ledger = Ledger()
    x = t + 100 if k == 32 else t
    path = OUT / f"train-{b}-{mode}-{x}.jsonl"
    first = Ledger()
    with path.open() as f:
        for i, r in enumerate(rows):
            digest = hashlib.sha256(user(r, mode).encode()).hexdigest()
            samples = []
            for j in range(k):
                o = json.loads(next(f))
                assert (o["idx"], o["k"], o["prompt_hash"]) == (i, j, digest)
                stop = o["finish"] == "stop"
                samples.append((o["text"], stop, int(stop and quality(r, o["text"], mode))))
            if i % 4 == 0:
                first.add(cells, i, samples[:1], mode)
            ledger.add(cells, i, samples, mode)
        assert not f.read()
    # This one-per-episode prefix uses the original ordering. Do not treat it
    # as a randomized estimate of an arbitrary-query policy.
    return dict(source=identity(str(path)), sample=ledger.summary(truth), prefix=first.summary(truth))


def online(b, mode, t, arm):
    rows, cells, truth = training()
    path = OUT / f"{mode}-{b}-{arm}-{t}"
    plan = load(path / "spec.json")["plan"]
    done = load(path / "done.json")
    assert plan["steps"] == done["steps"] == (128 if arm == "vanilla" else 96)
    record = [s for s in done["history"] if "grad_norm" in s]
    assert len(record) == plan["steps"]
    ledger = Ledger()
    trace = []
    files = []
    for j, s in enumerate(record):
        f = path / f"draw-{j:03d}.json"
        values = load(f)["samples"]
        files.append(identity(str(f)))
        assert len(values) == 256
        mixed = 0
        for k in range(32):
            i = plan["schedule"][32 * j + k]
            samples = []
            for idx, text, finish, reward, _, _ in values[k * 8 : k * 8 + 8]:
                assert idx == i and reward == int(finish == "stop" and quality(rows[i], text, mode))
                samples.append((text, finish == "stop", int(reward)))
            mixed += ledger.add(cells, i, samples, mode)
        assert s["step"] == j + 1 and math.isclose(s["frac_reward_zero_std"], 1 - mixed / 32, abs_tol=1e-6)
        ledger.zero_steps += int(not mixed)
        if j + 1 in (1, 2, 4, 8, 16, 32, 64, 96, 128):
            trace.append(ledger.summary(truth))
    assert trace[-1]["n"] + (0 if arm == "vanilla" else 8192) == done["feedback"] == 32768
    return dict(draws=hashof(files), spec=identity(str(path / "spec.json")), trace=trace)


def run(all_done, only_new):
    training()
    code = {n: identity(f"binding/{n}.py") for n in ("feedback", "public_match", "propagate", "curriculum", "task")}
    commit(ROOT / "check.json", dict(code=code, rows=1024, arms=ARMS, trials=TRIALS, modes=MODES))
    for b, mode, t in itertools.product((4, 8), MODES, TRIALS):
        for k in (8, 32) if mode == "base" else (8,):
            out = ROOT / f"survey-{b}-{mode}-{t}-{k}.json"
            if not (only_new and out.exists()):
                obj = survey(b, mode, t, k)
                commit(out, obj)
                a = obj["sample"]
                print(b, mode, t, k, a["known"], a["g_accepted"], a["g_mixed"], a["b_mixed"], flush=True)
        for arm in ARMS:
            name = f"{mode}-{b}-{arm}-{t}"
            out = ROOT / f"{name}.json"
            if only_new and out.exists():
                continue
            if all_done or (OUT / name / "done.json").exists():
                obj = online(b, mode, t, arm)
                commit(out, obj)
                a = obj["trace"][-1]
                print(
                    name, a["known"], a["g_accepted"], a["g_mixed"], a["b_mixed"], a["b_informative_zero"], flush=True
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    p.add_argument("--only-new", action="store_true")
    args = p.parse_args()
    run(args.complete, args.only_new)
