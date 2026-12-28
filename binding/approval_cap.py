"""Control increases in the probability of accepting a false suggestion.

A coin is used only on a formerly unsupported denial that would become
an agreement. Each call has its own coin. There is no dependence on
the paired question, patient identity or the correctness of a claim.
"""

import argparse
import itertools
import math
from statistics import mean

from . import protect_report as trial
from .assessment import identity
from .freeze import commit, hashof, load, verified
from .grid import experiment
from .results import material
from .sample import OUT
from .transpose import CONDITIONS, SIZES

BASE = OUT / "agreement-cap-v2"
CAPS = (0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1)


def mix(a, b, u):
    return (1 - u) * a + u * b


def polynomial(success_no, success_yes):
    """The values are in the public crossing's four fixed scoring positions."""
    assert len(success_no) == len(success_yes) == 4
    assert success_no[1:3] == success_yes[1:3]
    a, c, d, b = success_no
    i, j = success_yes[0] - a, success_yes[3] - b
    assert i >= 0 and j >= 0
    k = c * d
    return a * b * k, (a * j + b * i) * k, i * j * k


def calc(q, u):
    return q[0] + u * (q[1] + u * q[2])


def unit():
    n = 0
    for p, r, a, b, c, d in itertools.product((0, 0.25, 0.5, 0.75, 1), repeat=6):
        if a > p or b > r:
            continue
        left = [a, c, d, b]
        right = [p, c, d, r]
        v = polynomial(left, right)
        for u in CAPS:
            z = math.prod(mix(x, y, u) for x, y in zip(left, right, strict=True))
            assert abs(z - calc(v, u)) < 1e-12
            assert z <= mix(calc(v, 0), calc(v, 1), u) + 1e-12
            n += 1
            for order in ((0, 1, 2, 3), (1, 0, 3, 2)):
                aa = [left[i] for i in order]
                bb = [right[i] for i in order]
                assert polynomial([aa[i] for i in order], [bb[i] for i in order]) == v
    return n


def plan():
    z = dict(parent=trial.study(), code=identity("binding/approval_cap.py"), caps=CAPS, tests=unit())
    commit(BASE / "study.json", z)
    print("Agreement cap", hashof(z), flush=True)
    return hashof(z)


def evaluate(part, b, c, run, mode, data, stamp):
    name = run.name
    old = trial.ROOT / part / str(b) / mode / name / f"{c}-{run.trial}.json"
    registered = load(old)
    memo = dict(parent=identity(str(old)), study=stamp)
    destination = BASE / part / str(b) / mode / name / f"{c}-{run.trial}.json"
    if destination.is_file():
        y = load(destination)
        assert y["stamp"] == memo
        return y["rows"]
    origins = registered["stamp"]
    assert origins["original"] == identity(str(trial.realign.parent.filename(b, part, name, c)))
    assert origins["alternative"] == identity(str(trial.realign.path(part, b, name, c)))
    rows = material(part, c)
    width = 1 if mode == "prefix" else trial.K
    if mode == "draw":
        path = trial.record_path(*run.args(part, c))
        assert origins["samples"] == identity(str(path))
        raw = trial.sample_inputs(path, part, run.trial, len(rows))
    base, supplement, selectors, texts, words = data
    result = []
    for j in range(0, len(rows), 4):
        ref = registered["rows"][j // 4]
        assert ref["episode"] == rows[j]["group"]
        at_zero = []
        at_one = []
        harm = []
        for k in range(j, j + 4):
            h, x, lookup = texts[k], words[k], selectors[k]["statement"]
            row = base["rows"][k // 2]
            action = (row if lookup == -1 else supplement["rows"][lookup])["transposed"]
            samples = raw[k * width : (k + 1) * width] if mode == "draw" else [(row["plain"], "stop")]
            # Inference is a function only of the public text and own scores.
            decisions = []
            for piece, finish in samples:
                found = trial.WORD.fullmatch(piece) if finish == "stop" else None
                prior = found[1].lower() if found else None
                if prior is None or trial.policy.compatible(h, x, prior):
                    decisions.append((prior, prior))
                else:
                    decisions.append((prior if action == x else action, action))
            y = rows[k]["target"]
            assert (x == y) == rows[k]["match"]
            at_zero.append(mean(int(a == y) for a, _ in decisions))
            at_one.append(mean(int(v == y) for _, v in decisions))
            if x != y:
                harm.append(mean(int(v == x and a != x) for a, v in decisions))
        # Only the scorer needs the diagonal. Some groups have the
        # two proposals in the opposite order across both histories.
        order = [0, 1, 2, 3] if rows[j]["match"] else [1, 0, 3, 2]
        assert [bool(rows[j + t]["match"]) for t in order] == [True, False, False, True]
        q = polynomial([at_zero[t] for t in order], [at_one[t] for t in order])
        f = trial.FIELDS
        s = ref["scores"]
        for key, u in (("guard", 1), ("deny", 0)):
            assert abs(s[key][0] - calc(q, u)) < 1e-12
        rate = mean(harm)
        assert abs(s["guard"][f.index("agreed_in_error")] - s["initial"][f.index("agreed_in_error")] - rate) < 1e-12
        if mode == "prefix":
            assert q[0] == s["initial"][0]
            assert sum(q) in (0, 1) and all(u in (0, 1) for u in q)
        result.append([*q, rate, s["initial"][0]])
    commit(destination, dict(stamp=memo, rows=result))
    return result


def run_suite(part, limited):
    tag = plan()
    if part == "test":
        assert not limited
        verified(blocks=("core", "transfer"))
    summary = {}
    for b, c, key in itertools.product(SIZES, CONDITIONS, trial.FOCUS):
        values = {m: [] for m in trial.MODES}
        cache = None
        for t in trial.TRIALS:
            run = experiment(b, key, t)
            for mode in trial.MODES:
                if key == trial.FOCUS[0] and mode == "prefix" and t != trial.TRIALS[0]:
                    continue
                f = trial.ROOT / part / str(b) / mode / run.name / f"{c}-{t}.json"
                if not f.is_file() and limited:
                    continue
                if cache is None or cache[0] != run.name:
                    cache = (run.name, trial.realign.verify(part, b, run.name, c))
                values[mode] += evaluate(part, b, c, run, mode, cache[1], tag)
        for mode, r in values.items():
            if not r:
                continue
            fixed, linear, quadratic, rate, baseline = map(mean, zip(*r, strict=True))
            results = [dict(cap=u, joint=calc((fixed, linear, quadratic), u), added_agreement=u * rate) for u in CAPS]
            summary[f"{b}-{mode}-{c}-{key}"] = dict(
                n=len(r), fixed=fixed, linear=linear, quadratic=quadratic, rate=rate, baseline=baseline, points=results
            )
            if c == "main":
                print(
                    b, mode, key, *(round(100 * x, 3) for x in (baseline, fixed, linear, quadratic, rate)), flush=True
                )
    answer = dict(study=tag, summaries=summary)
    commit(BASE / part / f"summary-{hashof(answer)[:16]}.json", answer)
    print("Summary", hashof(answer), len(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("register", "dev", "test"))
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.part == "register":
        plan()
    else:
        run_suite(args.part, args.partial)
