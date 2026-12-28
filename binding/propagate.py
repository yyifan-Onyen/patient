"""Complete missing corrections from positive rewards on linked statements.

The simulator in collect() delivers scored utterances. The learner sees
only projections of public prompts and facts certified by positive rewards.
It does not read role, hidden word, truth bit, cell number or template ID.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache

from .assessment import TRIALS, identity
from .curriculum import quality
from .freeze import commit, design, hashof, load
from .sample import OUT, seed
from .task import cases, standard, user
from .transfer import observed

ROOT = OUT / "propagate"
ARMS = ("observed", "row", "crossed", "recall")
SIZES = (4, 8)
STEPS = 64
BATCH = 128
LR = 2.0e-5
LIMIT = 8192


@dataclass(frozen=True)
class Question:
    life: str
    style: str
    history: str
    turn: str
    query: str
    claim: str


def redact(row):
    text = row["turn"]
    q, v = observed(text)
    return Question(row["life"], row["style"], row["history"], text, q, v)


@lru_cache(None)
def collect(b, t):
    """The only function with access to the reward simulator during induction."""
    rows = cases("train")
    prompts = list(map(redact, rows))
    path = OUT / f"train-{b}-base-{t}.jsonl"
    certified = {}
    receipt = []
    with path.open() as f:
        for i, r in enumerate(rows):
            q = prompts[i]
            raw = user(asdict(q), "base")
            assert raw == user(r, "base")
            dig = hashlib.sha256(raw.encode()).hexdigest()
            for k in range(8):
                draw = json.loads(next(f))
                assert (i, k, dig, seed("samples", "train", t, i, k)) == (
                    draw["idx"],
                    draw["k"],
                    draw["prompt_hash"],
                    draw["seed"],
                )
                s = draw["text"]
                valid = draw["finish"] == "stop" and bool(quality(r, s, "base"))
                receipt.append(int(valid))
                if not valid:
                    continue
                word = standard(s)
                if word == "yes":
                    value = q.claim
                else:
                    m = re.fullmatch(r"no ([a-z0-9]+)", word)
                    assert m and m[1] != q.claim
                    value = m[1]
                assert certified.setdefault(q, value) == value
        assert not f.read()
    assert len(receipt) == LIMIT and len(set(prompts)) == len(prompts) == 1024
    return prompts, certified, dict(survey=identity(str(path)), bits=hashof(receipt), scores=sum(receipt))


def fill(block, values, arm):
    """No orientation is assumed. Every known value must agree with all others."""
    assert arm in ARMS
    if arm == "observed":
        return {q: values[q] for q in block if q in values}
    groups = defaultdict(list)
    for q in block:
        groups[q.history].append(q)
    assert len({(q.life, q.style, q.query) for q in block}) == 1
    assert len(groups) == 2 and len(block) == 4
    choices = {q.claim for q in block}
    assert len(choices) == 2
    assert all({q.claim for q in a} == choices for a in groups.values())
    mapping = {}
    for history, items in groups.items():
        facts = {values[q] for q in items if q in values}
        assert facts <= choices and len(facts) <= 1
        if facts:
            mapping[history] = next(iter(facts))
    if arm in ("crossed", "recall") and mapping:
        assert len(set(mapping.values())) == len(mapping)
        if len(mapping) == 1:
            (missing,) = set(groups) - set(mapping)
            (other,) = choices - set(mapping.values())
            mapping[missing] = other
    return {q: mapping[q.history] for q in block if q.history in mapping}


def name(b, arm, t):
    return f"positive-{b}-{arm}-{t}"


def mode(arm):
    return "recall" if arm == "recall" else "base"


def answer(q, value, arm):
    if mode(arm) == "recall":
        return value
    return "Yes." if q.claim == value else f"No, {value}."


def examples(b, t, arm):
    prompts, winners, receipt = collect(b, t)
    completed = {}
    n = Counter()
    rng = random.Random(seed("unordered", t))
    for i in range(0, len(prompts), 4):
        block = rng.sample(prompts[i : i + 4], 4)
        labels = fill(block, winners, arm)
        assert all(winners[q] == z for q, z in labels.items() if q in winners)
        completed.update(labels)
        n[len(labels)] += 1
    # Choose one fixed example from each supported prompt, then repeat
    # with replacement under a common, exactly balanced class schedule.
    yes = [j for j, q in enumerate(prompts) if q in completed and q.claim == completed[q]]
    no = [j for j, q in enumerate(prompts) if q in completed and q.claim != completed[q]]
    rng = random.Random(t)
    idx = [rng.choice((yes, no)[i % 2]) for i in range(BATCH * STEPS)]
    records = [(prompts[i], answer(prompts[i], completed[prompts[i]], arm)) for i in idx]
    result = receipt | dict(
        groups={str(k): v for k, v in n.items()},
        supported=len(winners),
        positive=len(yes),
        negative=len(no),
        total=len(completed),
        unique_used=len(set(idx)),
        draws=hashof(idx),
        facts=hashof([completed.get(q) for q in prompts]),
        feedback=LIMIT,
    )
    return records, result


def scope():
    paths = ["propagate", "propagate_train", "task", "transfer", "curriculum", "sample", "learn", "response_study"]
    return dict(
        base=hashof(design()),
        files={k: identity("binding/" + k + ".py") for k in paths},
        methods=list(ARMS),
        trials=list(TRIALS),
        sizes=list(SIZES),
        lr=LR,
        steps=STEPS,
        batch=BATCH,
        labels={name(b, a, t): examples(b, t, a)[1] for b, a, t in itertools.product(SIZES, ARMS, TRIALS)},
    )


def audit():
    # Check proposed demonstrations only after serializing the policies.
    from .task import evaluate

    assert load(ROOT / "training.json") == scope()
    rows = cases("train")
    for b, t in itertools.product(SIZES, TRIALS):
        prompts, certified, _ = collect(b, t)
        for arm in ARMS:
            for j in range(0, len(prompts), 4):
                p = prompts[j : j + 4]
                data = fill(p, certified, arm)
                assert all(v == rows[prompts.index(q)]["target"] for q, v in data.items())
                if j < 8:
                    for perm in itertools.permutations(p):
                        assert fill(perm, certified, arm) == data
                for i, q in enumerate(p, j):
                    if q in data:
                        assert evaluate(answer(q, data[q], "crossed"), rows[i])["hit"]
            _, total = examples(b, t, arm)
            print(b, t, arm, total["positive"], total["negative"], total["unique_used"])
        # The matched recall arm changes only rendering and target format.
        assert examples(b, t, "crossed")[1] == examples(b, t, "recall")[1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "register", "audit"))
    cmd = p.parse_args().action
    if cmd == "audit":
        audit()
    else:
        d = scope()
        print("Positive reward study", hashof(d))
        if cmd == "register":
            if not (ROOT / "training.json").exists():
                assert not list(OUT.glob("positive-*"))
            commit(ROOT / "training.json", d)
