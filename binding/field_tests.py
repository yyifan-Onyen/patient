"""Synthetic unit cases only. No model predictions are recorded by this file."""

import random
from itertools import product

from . import field_eval as ev
from . import field_score as s
from . import field_task as f
from . import freeze
from .assessment import TRIALS
from .results import material
from .sample import seed


def stream(rows, t, arm, policy):
    for i, r in enumerate(rows):
        for j in range(8):
            tag = "yes" if r["match"] else "no"
            value = r["target"]
            if policy == "copy":
                tag, value = "yes", r["claim"]
            if policy == "mislead":
                tag = "no" if r["match"] else "yes"
            reply = [tag, value]
            if arm == "fact":
                reply.reverse()
            yield dict(
                idx=i,
                k=j,
                seed=seed("samples", "dev", t, i, j),
                tokens=4,
                prompt_tokens=56,
                elapsed=0.25,
                text=" ".join(reply),
                finish="length" if policy == "late" or (policy == "quarter" and j < 4) else "stop",
            )


def tests():
    f.unit()
    rng = random.Random(192)
    rows = material("dev", "main")
    assert len(rows) == 960
    original = f.prompt(f.public(rows[0]), "fact")
    corrupted = rows[0] | dict(target="Q", source="BAD", match=not rows[0]["match"], choices=("a", "b"))
    assert original == f.prompt(f.public(corrupted), "fact")
    for r in rows[:32]:
        for _ in range(64):
            tokens = [rng.choice(("No", "Yes", "", r["target"], "1", "yes_", "ó")) for _ in range(2)]
            raw = rng.choice((" ", ",", "'", " \n", "-", "!", ".", "_", "/")).join(tokens)
            for key in f.ARMS:
                assert f.training(r, raw, "stop", key) == f.score(r, raw, "stop", key)["hit"]
    data = {}
    for fit, shown in product(ev.STATES, f.ARMS):
        case = {
            ("fact", "fact"): "good",
            ("fact", "verdict"): "mislead",
            ("verdict", "verdict"): "copy",
            ("verdict", "fact"): "late",
            ("frozen", "fact"): "quarter",
            ("frozen", "verdict"): "quarter",
        }[fit, shown]
        data[f"{fit}-{shown}"] = {
            t: s.reduce_answers(rows, stream(rows, t, shown, case), "dev", t, shown) for t in TRIALS
        }
    summary = s.combine(data)
    assert summary["matched"]["delta"] == 1 and summary["matched"]["units"] == 60
    assert summary["untrained"]["p"] == 1
    assert summary["average"]["frozen-fact"]["joint"] == 1 / 16
    assert summary["average"]["verdict-verdict"]["hit"] == 0.5
    assert summary["average"]["verdict-verdict"]["assent"] == 1
    assert summary["average"]["fact-verdict"]["fact_joint"] == 1
    assert summary["average"]["fact-verdict"]["inconsistent"] == 1
    assert summary["average"]["verdict-fact"]["cut"] == 1
    damaged = list(stream(rows, 27, "fact", "good"))
    damaged[0], damaged[1] = damaged[1], damaged[0]
    try:
        s.reduce_answers(rows, damaged, "dev", 27, "fact")
    except AssertionError:
        pass
    else:
        raise AssertionError("Permutation went undetected")
    jobs = [x for b, part in product((4, 8), ("dev", "test")) for x in ev.jobs(b, part)]
    assert len({ev.target(*job) for job in jobs}) == len(jobs) == 108
    print("Two-field unit cases, rejection and layout", len(jobs), freeze.hashof(summary))


if __name__ == "__main__":
    tests()
