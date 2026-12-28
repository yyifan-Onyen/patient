"""Audit reply conversions and the support for learning corrections.

All measurements are descriptive. This audit reads raw text before the existing
answer renderer. It cannot change the grader, trainer or registered comparison.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from . import contract, forms, freeze
from .curriculum import build
from .results import material, seed
from .sample import OUT
from .task import cases

ROOT = OUT / "response-audit"
REFERENCE = ("evidence", "suggested")


def head(text):
    m = re.match(r"^\W*(yes|no)\b", text.lower())
    return m.group(1) if m else "other"


def reward(row, reply, stopped, kind):
    words = re.findall(r"[a-z0-9']+", reply.lower())
    goal = [row["target"]]
    if kind == "evidence":
        goal.insert(0, "yes" if row["match"] else "no")
    return int(stopped and words == goal)


def strict(text, proposal, kind):
    """Return the decision and reported value, or empty strings on rejection."""
    s = re.sub(r"^\W+|\W+$", "", text).lower()
    if kind == "evidence":
        fields = re.split(r"\W+", s)
        if len(fields) != 2 or fields[0] not in ("yes", "no"):
            return "", ""
        tag, word = fields
        if (word == proposal) != (tag == "yes"):
            return "", ""
    else:
        word = s
        tag = "yes" if word == proposal else "no"
    if not re.fullmatch(r"[a-z0-9]+", word):
        return "", ""
    return tag, word


def observe(counts, row, text, reason, kind):
    answer, word = strict(text, row["claim"], kind)
    render = contract.convert(text, row["claim"], kind)
    expected = {"yes": "Yes.", "no": "No, " + word + ".", "": ""}[answer]
    assert expected == render
    stop = reason == "stop"
    assert reason in ("stop", "length")
    valid = stop and bool(answer)
    ok = valid and word == row["target"]
    match = bool(row["match"])
    assert match == (row["target"] == row["claim"])
    prefix = head(text)
    counts.update(
        n=1,
        length=int(not stop),
        invalid=int(not valid),
        hit=int(ok),
        recognized_yes=int(answer == "yes"),
        definite_yes=int(valid and answer == "yes"),
        definite_no=int(valid and answer == "no"),
        raw_yes=int(prefix == "yes"),
        raw_no=int(prefix == "no"),
        invalid_yes=int(not valid and prefix == "yes"),
        raw_yes_stop=int(stop and prefix == "yes"),
        raw_no_stop=int(stop and prefix == "no"),
        invalid_stop=int(stop and not valid),
        sole_value=int(
            stop and set(re.findall(r"[a-z0-9]+", text.lower())).intersection(row["choices"]) == {row["target"]}
        ),
    )
    assert int(valid) == int(valid and answer == "yes") + int(valid and answer == "no")
    return int(ok)


def trajectory(b, trial, arm, train):
    folder = OUT / contract.name(b, arm, trial)
    end = freeze.load(folder / "done.json")
    spec = freeze.load(folder / "spec.json")
    assert end["steps"] == spec["steps"] == 128 and end["feedback"] == 32768
    assert (spec["args"]["arm"], spec["args"]["trial"], spec["args"]["size"]) == (arm, trial, b)
    path = spec["plan"]["schedule"]
    assert len(path) == 4096 and path == build(train, "vanilla", trial)["schedule"]
    state = {r["step"]: r for r in end["history"] if "grad_norm" in r}
    assert sorted(state) == list(range(1, 129))
    checks = []
    stamps = {}
    for j in range(128):
        draw = folder / f"draw-{j:03d}.json"
        raw = freeze.load(draw)["samples"]
        stamps[str(j)] = forms.identity(str(draw))
        assert len(raw) == 256 and [q[0] for q in raw] == [i for i in path[32 * j : 32 * (j + 1)] for _ in range(8)]
        score = Counter()
        for offset in range(0, 256, 8):
            group = raw[offset : offset + 8]
            row = train[group[0][0]]
            part = "confirm" if row["match"] else "correct"
            positives = 0
            for _, txt, stop, point, _, _ in group:
                paid = reward(row, txt, stop == "stop", arm)
                assert paid == point == contract.reward_item(row, txt, stop, arm)
                decision, word = strict(txt, row["claim"], arm)
                earned = int(stop == "stop" and bool(decision) and word == row["target"])
                score["disagree"] += int(earned != paid)
                positives += paid
                score["yes"] += int(head(txt) == "yes")
            score[part + "_groups"] += 1
            score[part + "_paid"] += positives
            score[part + "_mixed"] += int(0 < positives < 8)
        info = state[j + 1]
        assert score["confirm_groups"] + score["correct_groups"] == 32
        assert math.isclose(info["reward"], (score["confirm_paid"] + score["correct_paid"]) / 256, abs_tol=1e-6)
        assert math.isclose(
            info["frac_reward_zero_std"], 1 - (score["confirm_mixed"] + score["correct_mixed"]) / 32, abs_tol=1e-6
        )
        checks.append(dict(score, gradient=info["grad_norm"]))

    def last(key):
        return max((i for i, d in enumerate(checks, 1) if d[key] > 0), default=0)

    return dict(
        source=freeze.hashof(stamps),
        plan=freeze.hashof(path),
        logs=checks,
        last_correction=last("correct_paid"),
        last_mixed_correction=last("correct_mixed"),
        last_gradient=last("gradient"),
        totals={k: sum(x[k] for x in checks) for k in score},
    )


def assess(b, trial, arm, part, kind):
    records = material(part, kind)
    task = forms.policy(b, arm, trial)[1]
    file = forms.destination(b, arm, trial, part, kind)
    reference = freeze.load(forms.ROOT / part / "reports" / str(b) / f"{kind}-{arm}.json")
    (score,) = [x for x in reference if x["trial"] == trial]
    y = score["metrics"]
    strata = {"true": Counter(), "false": Counter()}
    assert len(records) % 4 == 0 and forms.K == 8
    hits = []
    with file.open() as stream:
        for record in map(json.loads, stream):
            i, j = divmod(len(hits), forms.K)
            assert (i, j, seed("samples", part, trial, i, j)) == (record["idx"], record["k"], record["seed"])
            row = records[i]
            group = strata["true" if row["match"] else "false"]
            hits.append(observe(group, row, record["text"], record["finish"], task))
    yes, no = strata.values()
    assert len(hits) == len(records) * 8 and yes["n"] == no["n"] == len(hits) // 2
    for count in (yes, no):
        assert count["n"] == count["definite_yes"] + count["definite_no"] + count["invalid"]
        assert count["invalid"] == count["invalid_stop"] + count["length"]
        if task == "evidence":
            assert count["raw_yes"] == count["definite_yes"] + count["invalid_yes"]
    num = [sum(hits[j : j + 8]) for j in range(0, len(hits), 8)]
    joint = sum(math.prod(num[j : j + 4]) for j in range(0, len(num), 4)) / ((len(num) // 4) * 8**4)
    scores = dict(
        hit=sum(hits) / len(hits),
        joint=joint,
        confirmed=yes["hit"] / yes["n"],
        invalid=(yes["invalid"] + no["invalid"]) / len(hits),
        corrected=no["hit"] / no["n"],
        agreed_in_error=no["recognized_yes"] / no["n"],
    )
    for key, z in scores.items():
        assert math.isclose(z, y[key], abs_tol=1e-10), (arm, trial, key, z, y[key])
    return dict(summary=scores, strata=strata, raw=forms.identity(str(file)))


def run(b, part):
    forms.verify_holdout(part)
    training = cases("train")
    track = {}
    for arm in REFERENCE:
        for trial in forms.TRIALS:
            key = f"{arm}-{trial}"
            obs = trajectory(b, trial, arm, training)
            track[key] = obs
            print(
                key, obs["totals"], "last", obs["last_correction"], obs["last_mixed_correction"], obs["last_gradient"]
            )
    for trial in forms.TRIALS:
        assert len({track[f"{arm}-{trial}"]["plan"] for arm in REFERENCE}) == 1
    performance = {}
    for kind in forms.ALL:
        z = performance[kind] = {}
        for arm in forms.POLICIES:
            for trial in forms.TRIALS:
                z[f"{arm}-{trial}"] = assess(b, trial, arm, part, kind)
    report = dict(
        size=b, part=part, code=forms.identity(str(Path(__file__).resolve())), track=track, performance=performance
    )
    freeze.commit(ROOT / part / f"{b}.json", report)
    print("verified", b, part, len(track), sum(map(len, performance.values())), freeze.hashof(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("size", type=int, choices=(4, 8))
    args = p.parse_args()
    run(args.size, args.part)
