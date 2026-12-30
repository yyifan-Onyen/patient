"""Check closed-world program selection and a speaker-specific ambiguity.

Each call sees only the current history and statement. On novel syntax
a failed parse counts as a miss. No partner word is supplied at inference.
"""

import argparse
import itertools
import random
import re
import string
from collections import Counter
from dataclasses import replace
from statistics import mean

from .assessment import identity
from .freeze import commit, hashof, load, verified
from .route import OTHER, RETRACT, map_turn
from .route_fit import ROOT, SIZES, TRIALS, results, verify
from .rules import read_notes
from .sample import seed
from .task import TAGS, cases, evaluate
from .transfer import observed

CONDITIONS = ("main", "paraphrase", "rename", "aside", "reverse-aside")
ASIDE = "My neighbor says their own filing key is {}. It has nothing to do with my record. "
SPEAKER = "speaker"
ARMS = ("grammar", "nearest", "selected", SPEAKER)
TITLE = "speaker-perturbation"


def anonymize(text, i):
    # The set of marks is read by the perturbation generator only.
    words = sorted(set(re.findall(r"[a-z]+", text.lower())).intersection(set().union(*TAGS)))
    if not words:
        return text
    rng = random.Random(seed("nonce-mark", i))
    replacements = {}
    for w in words:
        nxt = "".join(rng.choices(string.ascii_lowercase, k=8))
        assert nxt not in text and nxt not in replacements.values()
        replacements[w] = nxt
    return re.sub(r"\b(?:" + "|".join(words) + r")\b", lambda m: replacements[m[0].lower()], text, flags=re.I)


def item(history, condition, i):
    if condition == "rename":
        return anonymize(history, i)
    if condition in ("aside", "reverse-aside"):
        extra = ASIDE.format("unchanged" if condition == "aside" else "reversed")
        return extra + history if i % 2 else history + " " + extra.strip()
    return history


def local(x, history):
    clauses = re.split(r"[.!?]", history.lower())
    flag = int(any(RETRACT.search(v) and not OTHER.search(v) for v in clauses))
    return replace(x, reverse=flag)


def policies():
    return [tuple(load(results(b, t))["results"]["balanced"]["program"]) for b, t in itertools.product(SIZES, TRIALS)]


def infer(history, turn, program, arm):
    if arm == "grammar":
        try:
            return read_notes(history, turn)
        except (ValueError, KeyError, IndexError, StopIteration):
            return None
    doc = map_turn(history, turn)
    if arm == SPEAKER:
        doc = local(doc, history)
    if arm == "nearest":
        return doc.predict((0, 0, 0, 0))
    return doc.predict(program)


def check(r, z):
    claim = observed(r["turn"])[1]
    reply = "" if z is None else "Yes." if claim == z else f"No, {z}."
    out = evaluate(reply, r)
    assert out["hit"] == int(z == r["target"])
    return out


def one(part, cond, program):
    rows = cases(part, paraphrase=cond == "paraphrase")
    predictions = {k: [] for k in ARMS}
    pairs = Counter()
    for i, r in enumerate(rows):
        h = item(r["history"], cond, i // 4)
        t = r["turn"]
        z = map_turn(h, t)
        pairs[z.repeats, z.paths, int(set(z.values) == set(r["choices"]))] += 1
        for k in ARMS:
            predictions[k].append(infer(h, t, program, k))
        if part == "train":
            assert predictions["selected"][-1] == predictions[SPEAKER][-1]
    output = {}
    for k, zs in predictions.items():
        checks = [check(r, z) for r, z in zip(rows, zs, strict=True)]
        n = len(rows)
        gs = []
        for i in range(0, n, 4):
            s = checks[i : i + 4]
            x = zs[i : i + 4]
            gs.append(
                dict(
                    source=rows[i]["source"],
                    group=rows[i]["group"],
                    level=rows[i]["level"],
                    ok=int(all(e["hit"] for e in s)),
                    empty=int(any(v is None for v in x)),
                    valid_pair=int(x[0] == x[1] and x[2] == x[3] and x[0] != x[2] and None not in x),
                )
            )
        output[k] = dict(
            joint=mean(g["ok"] for g in gs),
            hit=mean(c["hit"] for c in checks),
            missing=sum(z is None for z in zs),
            correct=sum(g["ok"] for g in gs),
            consistent=sum(g["valid_pair"] for g in gs),
            episodes=gs,
            predictions=hashof(zs),
        )
    print(part, cond, len(gs), *(f"{m}={v['correct']} ({v['missing']})" for m, v in output.items()), flush=True)
    return dict(n=len(gs), program=program, pairs={str(k): v for k, v in pairs.items()}, methods=output)


def scope():
    return dict(
        design=verify(),
        files={
            m: identity(f"binding/{m}.py")
            for m in ("route_eval", "route_fit", "route", "rules", "task", "alternative", "transfer")
        },
        fits={f"{b}-{t}": identity(str(results(b, t))) for b, t in itertools.product(SIZES, TRIALS)},
        variants=CONDITIONS,
        policies=ARMS,
        aside=ASIDE,
    )


def report(part):
    if part == "test":
        verified(blocks=("core",))
    rules = set(policies())
    assert len(rules) == 1
    chosen = next(iter(rules))
    report = {}
    for c in ("main",) if part == "train" else CONDITIONS:
        report[c] = one(part, c, chosen)
    commit(ROOT / f"{TITLE}-{part}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("register", "train", "tune", "dev", "test"))
    part = p.parse_args().part
    plan = scope()
    commit(ROOT / f"{TITLE}.json", plan)
    print("Policy transfer", hashof(plan), flush=True)
    if part != "register":
        report(part)
