"""One static, label-blind pass over public records. Shared exact prompts only."""

import argparse
import time
from dataclasses import asdict

import numpy as np

from . import aside as corpus
from . import freeze, response_study, sample, task
from . import memo_read as model
from .assessment import identity
from .freeze import attest, commit, hashof, load

CHUNK = 4
BATCH = 48
PLAN = corpus.ROOT / "readings.json"


def setup(write=False):
    plan = dict(
        runner=identity(__file__),
        inputs={
            m.__name__: identity(m.__file__)
            for m in (corpus, corpus.old, model, model.local, task, response_study, sample, freeze)
        },
        models={str(b): identity(str(attest(b))) for b in corpus.SIZES},
        samples=corpus.N,
        chunk=CHUNK,
        batch=BATCH,
        view="word",
        prompt="recall, no proposed answer or file ID",
        development=corpus.inspect_records("dev"),
        hold="Require separate statistical seal before any new design is rendered.",
    )
    if write and not PLAN.exists():
        assert not (corpus.ROOT / "scores").exists()
        commit(PLAN, plan)
    assert load(PLAN) == plan
    return hashof(plan)


def public_records(part):
    return [(item.visible, index) for g in corpus.designs(part) for index, item in enumerate(g.versions)]


def requests(public):
    table = []
    for i, record in enumerate(public):
        for h, p in enumerate(corpus.PERMS):
            y = record.realize(p)
            for j, way, k, prompt, vals in y.prompts():
                coords = (i, h, int(way == "value"), j, k)
                table.append((coords, prompt, vals))
    return table


def pack(public, logps):
    plan = requests(public)
    assert len(plan) == len(logps) == len(public) * 72
    a = np.full((len(public), 6, 2, 2, 3, 3), np.nan)
    for (coord, _, words), scores in zip(plan, logps, strict=True):
        assert np.isnan(a[coord]).all() and set(scores) == set(words)
        a[coord] = [scores[w] for w in words]
    assert np.isfinite(a).all() and (a <= 0.0).all()
    return a


def templates(public):
    return [asdict(r) for r in public]


def partitions(part, b, stamp):
    data = public_records(part)
    assert len(data) == 2 * len(corpus.FAMILIES) * corpus.N[part]
    for j in range(0, len(data), CHUNK * 2):
        rows = data[j : j + CHUNK * 2]
        public = [r[0] for r in rows]
        assert [r[1] for r in rows] == [0, 1] * CHUNK
        filename = corpus.ROOT / "scores" / part / str(b) / f"{j // 2:04d}.json"
        params = dict(size=b, part=part, start=j // 2, count=CHUNK, plan=stamp, inputs=hashof(templates(public)))
        yield filename, params, public


def table(engine, public):
    rows = requests(public)
    prompts = [r[1] for r in rows]
    choices = [r[2] for r in rows]
    scores = model.prefixes(engine, prompts, choices, "word")
    return pack(public, scores)


def validate(record, params):
    assert record["meta"] == params and record["wall"] > 0
    assert record["placement"]["gpu"] in list("4567")
    assert record["work"]["inputs"] >= params["count"] * 144
    a = np.asarray(record["scores"], dtype=float)
    assert a.shape == (params["count"] * 2, 6, 2, 2, 3, 3)
    assert np.isfinite(a).all() and (a <= 0).all()
    return a


def collect(b, part):
    stamp = setup()
    if part == "new":
        from . import aside_plan as lock

        lock.verify()
    engine = model.local.Reader(b, batch=BATCH)
    for path, params, public in partitions(part, b, stamp):
        if not path.exists():
            t = time.monotonic()
            before = engine.cost.copy()
            values = table(engine, public)
            work = engine.cost - before
            doc = dict(
                meta=params,
                scores=values.tolist(),
                work=dict(work),
                placement=engine.placement,
                wall=time.monotonic() - t,
            )
            validate(doc, params)
            commit(path, doc)
        doc = load(path)
        validate(doc, params)
        print(part, b, params["start"] + CHUNK, round(doc["wall"], 3), hashof(doc)[:22], flush=True)


def checks():
    seen = 0
    unique = set()
    for _, _tag, public in partitions("dev", 4, "dry"):
        cases = requests(public)
        scores = [{w: -1.0 - k for k, w in enumerate(reversed(options))} for _, _, options in cases]
        vals = pack(public, scores)
        assert (vals == [-3.0, -2.0, -1.0]).all()
        unique.update(hashof(asdict(prompt)) for _, prompt, _ in cases)
        seen += len(cases)
    assert seen == 80 * 144
    print("Development", seen, "distinct prompts", len(unique))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("cmd", choices=("save", "verify", "test", "run"))
    arg.add_argument("--size", type=int, choices=corpus.SIZES)
    arg.add_argument("--part", choices=corpus.N)
    a = arg.parse_args()
    if a.cmd == "test":
        checks()
    else:
        print("Reader", setup(a.cmd == "save"), flush=True)
        if a.cmd == "run":
            assert a.part and a.size
            collect(a.size, a.part)
