"""A separate held-out ledger for propagation of approved facts.

No new output is admitted into the frozen original comparisons.
"""

import argparse
import itertools
import json
import time

from .analysis import aggregate
from .assessment import identity, input_text, weights
from .freeze import attest, commit, design, hashof, load
from .propagate import ARMS, LIMIT, ROOT, SIZES, STEPS, TRIALS, mode, name, scope
from .results import compare, material, stats
from .sample import OUT, model, seed
from .update import FollowUp

CONDITIONS = ("main", "refuse", "unknown", "paraphrase", "prose", "dialogue")
CAP = 32
K = 8


def file(b, arm, t, part, cond):
    return ROOT / "outputs" / part / str(b) / arm / f"{t}-{cond}.jsonl"


def design_extra():
    training = load(ROOT / "training.json")
    assert training == scope()
    return dict(
        train=hashof(training),
        parent=hashof(design()),
        files={
            f: identity("binding/" + f + ".py")
            for f in ("positive_eval", "results", "update", "assessment", "analysis", "transfer")
        },
        trials=list(TRIALS),
        arms=list(ARMS),
        conditions=list(CONDITIONS),
        main_contrasts=[["row", "observed"], ["crossed", "row"], ["recall", "crossed"]],
        decoding=dict(cap=CAP, k=K, temp=0.7, top_k=20, top_p=0.8),
        dev=["main"],
    )


def register():
    dest = ROOT / "assessment.json"
    d = design_extra()
    if not dest.exists():
        assert not list((ROOT / "outputs").rglob("*.jsonl"))
    commit(dest, d)
    print("Positive fact evaluation", hashof(d))


def names(b):
    return itertools.product(ARMS, TRIALS)


def trained(b, arm, t):
    tag = name(b, arm, t)
    d = OUT / tag
    spec = load(d / "spec.json")
    done = load(d / "done.json")
    reg = load(ROOT / "training.json")
    assert hashof(reg) == spec["design"] and spec["plan"] == reg["labels"][tag]
    assert done["steps"] == STEPS and done["feedback"] == LIMIT and done["weights"] == weights(tag)
    assert any(float(x.get("grad_norm", 0)) > 0 for x in done["history"])
    return dict(spec=hashof(spec), done=hashof(done), weights=done["weights"])


def query(b, arm, t, part, cond):
    rows = material(part, cond)
    prompts = [input_text(r, mode(arm), cond) for r in rows]
    meta = dict(
        design=hashof(load(ROOT / "assessment.json")),
        arm=arm,
        t=t,
        size=b,
        base=model(b),
        prompts=hashof(prompts),
        train=trained(b, arm, t),
        part=part,
        cond=cond,
        n=len(prompts) * K,
    )
    return rows, prompts, meta


def checked(b, arm, t, part, cond):
    rows, _, meta = query(b, arm, t, part, cond)
    p = file(b, arm, t, part, cond)
    stored = load(p.with_suffix(".json"))
    assert stored["gpu"] and stored["meta"] == meta
    assert sum(1 for _ in p.open()) == meta["n"]
    return rows, p


def bundle(b):
    d = design_extra()
    assert load(ROOT / "assessment.json") == d
    m = {name(b, a, t): trained(b, a, t) for a, t in names(b)}
    dev = {name(b, a, t): identity(str(checked(b, a, t, "dev", "main")[1])) for a, t in names(b)}
    return dict(size=b, basis=hashof(d), checkpoints=m, development=dev)


def authorize(b, part):
    attest(str(b))
    assert load(ROOT / "assessment.json") == design_extra()
    if part == "test":
        commit(ROOT / f"held-{b}.json", bundle(b))
    else:
        assert part == "dev"


def run(part, b, arms, trials):
    authorize(b, part)
    conditions = ("main",) if part == "dev" else CONDITIONS
    worker = None
    for t, a, c in itertools.product(trials, arms, conditions):
        tag = name(b, a, t)
        rows, prompts, meta = query(b, a, t, part, c)
        p = file(b, a, t, part, c)
        if p.exists():
            checked(b, a, t, part, c)
            continue
        if worker is None:
            worker = FollowUp(b)
        commit(p.with_suffix(".json"), dict(meta=meta, gpu=worker.gpu))
        start = time.time()
        partial = p.with_suffix(".part")
        with partial.open("w") as f:
            for j in range(0, len(rows), 128):
                inputs = [
                    (v, seed("samples", part, t, i, k)) for i, v in enumerate(prompts[j : j + 128], j) for k in range(K)
                ]
                records = worker.decode(tag, inputs, CAP)
                for i, ((_, s), x) in enumerate(zip(inputs, records, strict=True)):
                    assert x["prompt_tokens"] + CAP <= 1024
                    print(json.dumps(dict(idx=j + i // K, k=i % K, seed=s, **x)), file=f)
        assert sum(1 for _ in partial.open()) == meta["n"]
        partial.rename(p)
        print("collected", part, tag, c, meta["n"], round(time.time() - start, 2), flush=True)


def score(b, a, t, part, c):
    rows, p = checked(b, a, t, part, c)
    with p.open() as f:
        result = stats(rows, list(map(json.loads, f)), mode(a), c, part, t)
    result.update(name=name(b, a, t), trial=t, arm=a)
    return result


def report(part, b):
    authorize(b, part)
    d = load(ROOT / "assessment.json")
    audit = {}
    for c in d["dev"] if part == "dev" else CONDITIONS:
        archive = {arm: [score(b, arm, t, part, c) for t in TRIALS] for arm in ARMS}
        out = {arm: aggregate(data) for arm, data in archive.items()}
        critical = ("leak",) if c in ("unknown", "refuse") else ("joint", "corrected", "misreject", "outside")
        deltas = {
            a + " vs " + z: {
                k: compare(archive[a], archive[z], k, safety=k in ("leak", "misreject", "outside")) for k in critical
            }
            for a, z in d["main_contrasts"]
        }
        files = {str(file(b, a, t, part, c)): identity(str(file(b, a, t, part, c))) for a, t in names(b)}
        record = dict(design=hashof(d), data=out, comparisons=deltas, records=files)
        commit(ROOT / "report" / part / f"{b}-{c}.json", record)
        audit[c] = hashof(record)
        print(b, part, c, {m: round(100 * out[m]["avg"][critical[0]], 2) for m in out}, flush=True)
    commit(ROOT / "report" / part / f"{b}-checked.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("register", "dev", "test", "report"))
    p.add_argument("b", type=int, choices=SIZES, nargs="?")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--trials", type=int, nargs="+", choices=TRIALS, default=TRIALS)
    p.add_argument("--part", choices=("dev", "test"), default="dev")
    a = p.parse_args()
    if a.action == "register":
        register()
    elif a.action == "report":
        report(a.part, a.b)
    else:
        run(a.action, a.b, a.arms, a.trials)
