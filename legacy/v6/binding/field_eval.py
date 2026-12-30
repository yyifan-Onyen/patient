"""Two-field response collection. Inference receives public turns only."""

import argparse
import json
from itertools import product

from . import field_register as gate
from . import field_task as task
from .assessment import TRIALS, K, identity, weights
from .forms import Supplement
from .freeze import commit, hashof
from .results import material
from .sample import seed

STATES = ("frozen", "fact", "verdict")


def conditions(part):
    assert part in ("dev", "test")
    return ("main", "paraphrase") if part == "test" else ("main",)


def jobs(b, part):
    for kind, t, fit, shown in product(conditions(part), TRIALS, STATES, task.ARMS):
        yield (b, part, kind, t, fit, shown)


def target(b, part, kind, t, fit, shown):
    return task.ROOT / part / str(b) / f"{kind}-{fit}-{shown}-{t}.jsonl"


def describe(job, plan):
    b, part, kind, t, fit, shown = job
    name = f"frozen-{b}" if fit == "frozen" else task.name(b, fit, t)
    texts = [task.prompt(task.public(r), shown) for r in material(part, kind)]
    spec = dict(
        plan=plan,
        job=list(job),
        name=name,
        weights=weights(name),
        n=len(texts) * K,
        prompts=hashof(texts),
        temperature=0.7,
        cap=32,
        k=K,
        top_k=20,
        top_p=0.8,
    )
    return spec, texts


def verify(job, plan):
    spec, _ = describe(job, plan)
    f = target(*job)
    record = json.loads(f.with_suffix(".json").read_bytes())
    assert record["spec"] == spec and identity(str(f)) == record["data"]
    return hashof(record)


def generate(reader, job, plan):
    f = target(*job)
    b, part, _kind, t, _fit, _shown = job
    assert b == reader.b
    if f.with_suffix(".json").is_file():
        return verify(job, plan)
    f.parent.mkdir(exist_ok=True, parents=True)
    spec, texts = describe(job, plan)
    scratch = f.with_suffix(".partial")
    if not f.is_file():
        start = 0
        if scratch.is_file():
            with scratch.open() as stream:
                for x in map(json.loads, stream):
                    assert (x["idx"], x["k"]) == divmod(start, K)
                    assert x["seed"] == seed("samples", part, t, x["idx"], x["k"])
                    start += 1
            assert start % (128 * K) == 0 or start == spec["n"]
        with scratch.open("a") as stream:
            for i in range(start // K, len(texts), 128):
                batch = [
                    (q, seed("samples", part, t, j, k)) for j, q in enumerate(texts[i : i + 128], i) for k in range(K)
                ]
                replies = reader.decode(spec["name"], batch, 32)
                for m, ((_, key), row) in enumerate(zip(batch, replies, strict=True)):
                    idx, k = divmod(m, K)
                    assert 0 <= row["tokens"] <= 32
                    print(json.dumps(dict(row, idx=i + idx, k=k, seed=key)), file=stream)
                stream.flush()
        scratch.rename(f)
    assert sum(1 for _ in f.open()) == spec["n"]
    # Validate all draws, including a previously written complete shard.
    for i, x in enumerate(map(json.loads, f.open())):
        idx, k = divmod(i, K)
        assert (x["idx"], x["k"], x["seed"]) == (idx, k, seed("samples", part, t, idx, k))
        assert x["finish"] in ("stop", "length")
    commit(f.with_suffix(".json"), dict(spec=spec, data=identity(str(f)), gpu=reader.gpu))
    return verify(job, plan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("dev", "test"))
    ap.add_argument("size", choices=(4, 8), type=int)
    args = ap.parse_args()
    version = gate.pin() if args.part == "test" else gate.check()
    engine = Supplement(args.size)
    for job in jobs(args.size, args.part):
        print(job, generate(engine, job, version), flush=True)
