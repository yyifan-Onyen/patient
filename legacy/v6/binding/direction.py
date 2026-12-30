"""Eligibility for practicing corrections using only the current survey."""

import hashlib
import json
import random
from collections import Counter, defaultdict

from .assessment import TRIALS, K, identity
from .curriculum import build, priors, quality
from .freeze import commit, hashof
from .imbalance import association
from .sample import OUT, seed
from .task import cases, standard, user

ARM = {"signal": "paired", "signalshuffle": "shuffle"}
ROOT = OUT / "direction"


def file(b, t, arm):
    return ROOT / f"{b}-{arm}-{t}.json"


def indicators(rows, b, t):
    survey = OUT / f"train-{b}-base-{t}.jsonl"
    scale = []
    with survey.open() as stream:
        for i, row in enumerate(rows):
            fingerprint = hashlib.sha256(user(row, "base").encode()).hexdigest()
            rewards = []
            affirmative = []
            for k in range(K):
                x = json.loads(next(stream))
                assert x["idx"] == i and x["k"] == k and x["seed"] == seed("samples", "train", t, i, k)
                assert x["prompt_hash"] == fingerprint
                ok = x["finish"] == "stop"
                rewards.append(int(ok and quality(row, x["text"], "base")))
                affirmative.append(int(ok and standard(x["text"]) == "yes"))
            sign = association(rewards, affirmative)
            scale.append(max(0.0, -sign))
            assert (sign < 0) == (sum(affirmative) > 0 and sum(rewards) > 0 and not row["match"])
        assert not stream.read()
    return scale, identity(str(survey))


def plans(b, t):
    rows = cases("train")
    q = priors(rows, b, t, "base")
    scale, record = indicators(rows, b, t)
    strata = defaultdict(list)
    for i, x in enumerate(rows):
        strata[x["rel"], x["cell"]].append(i)
    assert len(strata) == 16
    no_signal = [z for z in sorted(strata) if not any(scale[i] for i in strata[z])]
    for a, original in ARM.items():
        p = build(rows, original, t, q)
        weights = p["weights"].copy()
        for k in sorted(strata):
            if k in no_signal:
                continue
            for i in strata[k]:
                weights[i] *= scale[i]
        order = []
        rng = random.Random(seed("priority", t))
        for j in range(96):
            order += p["schedule"][32 * j : 32 * j + 16]
            for pos in sorted(strata):
                candidates = strata[pos]
                assert len(candidates) == 64
                index = rng.choices(candidates, weights=[weights[i] for i in candidates], k=1)[0]
                assert pos in no_signal or scale[index] > 0.0
                order.append(index)
        assert len(order) == 3072
        d = dict(
            method=a,
            trial=t,
            size=b,
            original=original,
            schedule=order,
            steps=96,
            weights=weights,
            scores=q,
            donors=p["donors"],
            eligibility=scale,
            fallback=no_signal,
            original_schedule=hashof(p["schedule"]),
            survey=record,
        )
        yield a, json.loads(json.dumps(d))


def check_pair(a, b):
    assert a["method"] == "signal" and b["method"] == "signalshuffle"
    for k in ("trial", "size", "eligibility", "scores", "fallback", "survey"):
        assert a[k] == b[k]
    rows = cases("train")
    for j in range(96):
        i = j * 32
        assert a["schedule"][i : i + 16] == b["schedule"][i : i + 16]
        for values in (a, b):
            r = values["schedule"][i : i + 32]
            assert len({(rows[k]["rel"], rows[k]["cell"]) for k in r}) == 16
            assert Counter((rows[k]["rel"], rows[k]["cell"]) for k in r) == dict.fromkeys(
                ((x, y) for x in range(4) for y in range(4)), 2
            )
    assert a["schedule"] != b["schedule"]


def confirm(b, t):
    ab = dict(plans(b, t))
    check_pair(*ab.values())
    for arm, p in ab.items():
        commit(file(b, t, arm), p)
    x, y = ab.values()
    print(
        b,
        t,
        "support",
        sum(v > 0 for v in x["eligibility"]),
        "fallback",
        len(x["fallback"]),
        "distinct",
        len(set(x["schedule"])),
        len(set(y["schedule"])),
        "slots changed",
        sum(i != j for i, j in zip(x["schedule"], y["schedule"], strict=True)),
        "of",
        1536,
    )


def read(b, t, arm):
    d = json.loads(file(b, t, arm).read_text())
    assert d["trial"] == t and d["method"] == arm and d["size"] == b
    assert hashof(d) == hashof(dict(plans(b, t))[arm])
    return d


if __name__ == "__main__":
    for b in (4, 8):
        for t in TRIALS:
            confirm(b, t)
