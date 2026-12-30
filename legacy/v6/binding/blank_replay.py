"""Episode-level replay of a selective program using the original survey.

The neural branch is run exactly as recorded. No reply is resampled. The
program cannot see an assertion or its gold answer. Each speaker would get
one decision about which branch to use, independent of the clinician's word.
"""

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np

from .assessment import TRIALS, identity, input_text
from .blank_path import BUDGET, predict
from .blank_study import BACKUPS, ROOT, VARIANTS, locked, predict_all
from .freeze import OUT, SIZES, commit, hashof, load, verified
from .grid import experiment
from .results import record_path, stats
from .transpose import CONDITIONS, inputs

PREFIX = "Let me confirm that "
JOIN = "select+recall/paired"


def fitted(b, t):
    locked()
    obj = load(ROOT / "fits" / f"{b}-{t}.json")
    assert obj["scores"] == identity(str(OUT / f"train-{b}-recall-{t}.jsonl"))
    assert obj["b"] == b and obj["t"] == t
    rule = obj["rule"]
    return rule | dict(frames=tuple(rule["frames"]))


def wording(question, mode):
    if mode == "lead":
        return PREFIX + question[0].lower() + question[1:]
    if mode == "bare":
        s = question.removesuffix(".")
        if s[:len(PREFIX)].lower() == PREFIX.lower():
            return s[len(PREFIX):]
        return s
    raise ValueError(mode)


def program_scores(rows, answer):
    labels = [r["target"] for r in rows[::2]]
    assert len(labels) == len(answer)
    total = Counter()
    groups = []
    for j in range(0, len(answer), 2):
        a = answer[j:j+2]
        ok = [v == t for v, t in zip(a, labels[j:j+2], strict=True)]
        full = int(None not in a)
        hit = int(all(ok))
        total.update(active=2-a.count(None), correct=sum(ok), complete=full, solved=hit)
        groups.append((rows[2*j]["source"], full, hit))
    return dict(n=len(groups), scores=dict(total), groups=groups, prediction=hashof(answer))


@lru_cache(None)
def panel(part, condition):
    """Only the non-neural control receives changed questions, never neural replays."""
    locked()
    if part == "test":
        assert verified(("core", "transfer"))
    rows, docs = inputs(part, condition)
    rules = [fitted(b, t) for b, t in itertools.product(SIZES, TRIALS)]
    assert all((r["frames"], r["weights"], r["variants"]) ==
               (rules[0]["frames"], rules[0]["weights"], rules[0]["variants"]) for r in rules)
    rule = rules[0]
    pred = predict_all(rule, docs)
    answer = {k: [a[k] for a in pred] for k in VARIANTS}
    # These variants measure abstention and conditional correctness, without fallbacks.
    more = {mode: [predict(rule, d.history, wording(d.query, mode)) for d in docs] for mode in ("bare", "lead")}
    out = {k: program_scores(rows, y) for k, y in (answer | more).items()}
    commit(ROOT / part / f"question-{condition}.json", dict(study=locked(), table=out))
    print(part, condition, len(docs)//2, "solved/attempted", {
        k: (v["scores"]["solved"], v["scores"]["complete"]) for k, v in out.items()
    }, flush=True)
    return rows, answer


def raw(run, part, condition, rows):
    p = record_path(*run.args(part, condition))
    meta = load(p.with_suffix(".json"))
    text = [input_text(r, run.mode, condition) for r in rows]
    assert meta["inputs"] == hashlib.sha256(json.dumps(text).encode()).hexdigest()
    assert run.mode == "recall" and (meta["trial"], meta["k"], meta["limit"]) == (run.trial, 8, 32)
    if not run.name.startswith("frozen"):
        done, spec = [load(OUT / run.name / f"{k}.json") for k in ("done", "spec")]
        assert done["steps"] == 96 and done["feedback"] == BUDGET + 96 * 256
        assert spec["args"]["mode"] == "recall" and spec["args"]["trial"] == run.trial
    with p.open() as f:
        samples = [json.loads(line) for line in f]
    return samples, [identity(str(p)), identity(str(p.with_suffix(".json")))]


def switch(samples, answers):
    for s in samples:
        value = answers[s["idx"] // 2]
        if value is None:
            yield s
        else:
            # Count the analytic branch separately. No language-model tokens or calls.
            yield s | dict(text=value, finish="stop", prompt_tokens=0, tokens=0, elapsed=0.)


def single(rows, answer, run, part, c):
    samples, source = raw(run, part, c, rows)
    outputs = {}
    for method in ("baseline", *VARIANTS):
        use = method == "baseline"
        y = samples if use else list(switch(samples, answer[method]))
        num = 0 if use else 16 * sum(z is not None for z in answer[method])
        result = stats(rows, y, "recall", c, part, run.trial)
        assert result["compute"]["N"] == len(y)
        payload = dict(
            metrics=result["metrics"], compute=result["compute"], analytic=num, neural=len(y)-num,
            source=source, claim=run.method, inputs=len(rows), condition=c, trial=run.trial,
            episodes=[(z["source"], z["episode"], z["joint"]) for z in result["groups"]],
        )
        outputs[run.method if use else method+"+"+run.method] = payload
    return outputs


def contrast(pairs, draws=10000):
    """Marginal over episodes. Cluster-resample profiles with original group counts."""
    cells = defaultdict(list)
    by_trial = {}
    for t, (a, b) in zip(TRIALS, pairs, strict=True):
        assert a["trial"] == t == b["trial"]
        enrolled = []
        for (s, i, x), (z, j, y) in zip(a["episodes"], b["episodes"], strict=True):
            assert s == z and i == j
            cells[s].append(x-y)
            enrolled.append(x-y)
        by_trial[str(t)] = mean(enrolled)
    delta = np.asarray([[sum(cells[k]), len(cells[k])] for k in sorted(cells)], dtype=float)
    num, denom = delta.sum(axis=0)
    diff = num / denom
    assert abs(mean(by_trial.values()) - diff) < 1.e-12
    rng = np.random.default_rng(8239)
    values = []
    for j in range(0, draws, 500):
        idx = rng.integers(0, len(delta), size=(min(draws-j, 500), len(delta)))
        batch = delta[idx].sum(axis=1)
        values.extend(batch[:, 0] / batch[:, 1])
    limits = np.quantile(values, [.025, .975]).tolist()
    return dict(profiles=len(delta), trials=by_trial, delta=float(diff), interval=limits, bootstrap=draws)


def run(part, condition, b):
    rows, answer = panel(part, condition)
    reads = defaultdict(list)
    for method, t in itertools.product(BACKUPS, TRIALS):
        trial = experiment(b, method, t)
        for label, result in single(rows, answer, trial, part, condition).items():
            reads[label].append(result)
    scores = {
        k: dict(joint=mean(v["metrics"]["joint"] for v in vv), calls=mean(v["neural"] for v in vv),
                trials=[v["metrics"]["joint"] for v in vv]) for k, vv in reads.items()
    }
    vs = ("recall/paired", "select+frozen/recall", "select+recall/shuffle", "strict+recall/paired",
          "select+recall/uniform", "context+recall/paired")
    comparisons = {k: contrast(zip(reads[JOIN], reads[k], strict=True)) for k in vs}
    dst = ROOT / part / f"{b}-{condition}.json"
    commit(dst, dict(study=locked(), held=part == "test", arms=reads, summary=scores, comparisons=comparisons))
    print(b, part, condition, {
        k: round(100 * scores[k]["joint"], 2) for k in (JOIN, *vs)
    }, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("dev", "test"))
    cli.add_argument("--questions-only", action="store_true")
    args = cli.parse_args()
    for c in CONDITIONS:
        panel(args.part, c)
        if args.questions_only or (args.part == "dev" and c != "main"):
            continue
        for b in SIZES:
            run(args.part, c, b)
