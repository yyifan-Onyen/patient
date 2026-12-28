"""Read registered two-field trajectories and score all crossed histories."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import product
from statistics import mean

from . import diagnostics, freeze
from . import field_eval as ev
from . import field_register as gate
from . import field_task as task
from .assessment import TRIALS, identity
from .curriculum import build
from .results import material
from .sample import OUT, seed
from .task import cases


def trajectory(b, t, arm, plan):
    folder = OUT / task.name(b, arm, t)
    state = freeze.load(folder / "done.json")
    spec = freeze.load(folder / "spec.json")
    assert spec["registration"] == plan and spec["args"] == dict(arm=arm, size=b, trial=t)
    assert state["steps"] == 128 and state["feedback"] == 32768
    assert spec["micro"] == (32 if b == 4 else 16)
    train = cases("train")
    order = build(train, "vanilla", t)["schedule"]
    assert spec["plan"]["schedule"] == order
    stream = {d["step"]: d for d in state["history"] if "grad_norm" in d}
    assert list(sorted(stream)) == list(range(1, 129))
    diagnostics = []
    files = {}
    assert len(list(folder.glob("draw-*.json"))) == 128
    for j in range(128):
        p = folder / f"draw-{j:03d}.json"
        files[str(j)] = identity(str(p))
        data = freeze.load(p)["samples"]
        assert len(data) == 256
        activity = Counter()
        for k in range(32):
            i = order[32 * j + k]
            row = train[i]
            target = "confirm" if row["match"] else "correct"
            good = 0
            for idx, text, finish, paid, n, m in data[k * 8 : k * 8 + 8]:
                assert idx == i and 0 <= m <= 24 and n + 24 <= 512
                assert paid == task.training(row, text, finish, arm) == task.score(row, text, finish, arm)["hit"]
                activity.update(prompt=n, answer=m, clipped=int(finish == "length"))
                good += int(paid)
            activity[target + "_rewards"] += good
            activity[target + "_groups"] += 1
            activity[target + "_mixed"] += int(0 < good < 8)
        ref = stream[j + 1]
        reward = (activity["confirm_rewards"] + activity["correct_rewards"]) / 256
        mixed = activity["confirm_mixed"] + activity["correct_mixed"]
        assert math.isclose(ref["reward"], reward, abs_tol=1e-6)
        assert math.isclose(ref["frac_reward_zero_std"], 1 - mixed / 32, abs_tol=1e-6)
        diagnostics.append(dict(activity, step=j + 1, gradient=ref["grad_norm"]))
    return dict(
        plan=plan,
        history=diagnostics,
        draws=freeze.hashof(files),
        state=freeze.hashof(state),
        schedule=freeze.hashof(order),
        seconds=state["total_seconds"],
        peak=state["peak_gib"],
        counts={k: sum(o.get(k, 0) for o in diagnostics) for k in sorted(activity)},
        last_grad=max((o["step"] for o in diagnostics if o["gradient"] > 0), default=0),
        last_positive=max((o["step"] for o in diagnostics if o["correct_rewards"]), default=0),
    )


def reduce_answers(rows, data, part, t, shown):
    assert len(rows) % 4 == 0
    casescores = defaultdict(lambda: defaultdict(list))
    totals = Counter()
    raw = iter(data)
    for r in range(0, len(rows), 4):
        idx = rows[r]["source"]
        event = casescores[idx]
        assert [x["cell"] for x in rows[r : r + 4]] == [0, 1, 2, 3]
        assert all(x["source"] == idx for x in rows[r : r + 4])
        assert sum(x["match"] for x in rows[r : r + 4]) == 2
        bycell = []
        for i in range(r, r + 4):
            answers = []
            for j in range(8):
                z = next(raw)
                assert (z["idx"], z["k"], z["seed"]) == (i, j, seed("samples", part, t, i, j))
                assert z["tokens"] <= 32 and z["prompt_tokens"] + 32 <= 1024
                totals.update(n=1, elapsed=z["elapsed"], prompt=z["prompt_tokens"], answer=z["tokens"])
                y = task.score(rows[i], z["text"], z["finish"], shown)
                assert y["hit"] == task.training(rows[i], z["text"], z["finish"], shown)
                for k, v in y.items():
                    event[k].append(v)
                answers.append(y)
            bycell.append(answers)
        for criterion in ("hit", "fact", "tag"):
            joint = math.prod(mean(x[criterion] for x in cell) for cell in bycell)
            event["joint" if criterion == "hit" else criterion + "_joint"].append(joint)
    assert next(raw, None) is None
    assert {len(event["joint"]) for event in casescores.values()} == {4}
    scores = {s: {k: mean(v) for k, v in event.items()} for s, event in casescores.items()}
    avg = {k: mean(r[k] for r in scores.values()) for k in next(iter(scores.values()))}
    assert math.isclose(avg["hit"], (avg["confirm"] + avg["correct"]) / 2, abs_tol=1.0e-12)
    assert avg["joint"] <= min(avg["fact_joint"], avg["tag_joint"])
    return dict(by_source=scores, average=avg, resources=totals)


def measure(job, plan):
    stamp = ev.verify(job, plan)
    _, part, kind, t, _, shown = job
    with ev.target(*job).open() as stream:
        report = reduce_answers(material(part, kind), map(json.loads, stream), part, t, shown)
    return dict(report, receipt=stamp)


def contrast(data, left, right):
    trials = [(data[left][t]["by_source"], data[right][t]["by_source"]) for t in TRIALS]
    ids = sorted(trials[0][0])
    assert all(sorted(col) == ids for trial in trials for col in trial)
    diff = [[a[i]["joint"] - b[i]["joint"] for i in ids] for a, b in trials]
    vector = [mean(v) for v in zip(*diff, strict=True)]
    study = diagnostics.infer(vector)
    results = {k: float(study[k]) for k in ("delta", "lo", "hi", "p")}
    return dict(results, trials=list(map(mean, diff)), left=left, right=right, units=len(ids))


def combine(record):
    means = {}
    for key, items in record.items():
        assert sorted(items) == list(TRIALS)
        means[key] = {
            metric: mean(entry["average"][metric] for entry in items.values()) for metric in items[TRIALS[0]]["average"]
        }
    return dict(
        average=means,
        matched=contrast(record, "fact-fact", "verdict-verdict"),
        untrained=contrast(record, "frozen-fact", "frozen-verdict"),
        change_after_fact=contrast(record, "fact-fact", "fact-verdict"),
        change_after_verdict=contrast(record, "verdict-fact", "verdict-verdict"),
    )


def run(part):
    version = gate.check()
    plan = gate.pin() if part == "test" else version
    per_run = {}
    for b, t, a in product(gate.SIZES, TRIALS, task.ARMS):
        per_run[task.name(b, a, t)] = trajectory(b, t, a, version)
    results = {}
    summary = {}
    for b in gate.SIZES:
        result = results[str(b)] = {}
        for job in ev.jobs(b, part):
            _, _, kind, t, fit, shown = job
            variants = result.setdefault(kind, {})
            packed = variants.setdefault(fit + "-" + shown, {})
            assert str(t) not in packed
            packed[str(t)] = measure(job, plan)
        tables = summary[str(b)] = {}
        for kind, variants in result.items():
            assert len(variants) == 6
            tables[kind] = combine({k: {int(t): r for t, r in scores.items()} for k, scores in variants.items()})
    adjusted = diagnostics.holm([s["main"]["matched"]["p"] for s in summary.values()])
    for q, (b, s) in zip(adjusted, summary.items(), strict=True):
        s["main"]["matched"]["holm"] = q
        print(part, b, s["main"]["matched"])
    value = dict(scope=plan, part=part, training=per_run, runs=results, tables=summary)
    freeze.commit(task.ROOT / "reports" / (part + ".json"), value)
    print("records", len(per_run), freeze.hashof(value))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    run(p.parse_args().part)
