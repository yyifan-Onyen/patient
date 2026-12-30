"""Independent deterministic study of matched lexical interventions.

The primary evaluations and their immutable plan are left unchanged.
"""

import argparse
import itertools
import time
from dataclasses import asdict

from .assessment import TRIALS, identity, weights
from .freeze import attest, commit, design, hashof, load, validate
from .grid import experiment
from .involution import ROOT, VIEWS, Reader, grade, read, visible
from .results import material
from .sample import model

CONDITIONS = ("main", "paraphrase", "dialogue", "prose")
ARM = ("recall/vanilla", "recall/paired", "recall/shuffle")
VIEW = "word"
BATCH = 32
SIZES = (4, 8)


def methods(b):
    return [f"frozen-{b}"] + [experiment(b, m, t).name for t in TRIALS for m in ARM]


def filename(b, part, name, c):
    assert name in methods(b) and part in ("dev", "test") and c in CONDITIONS
    return ROOT / part / name / (c + ".json")


def code():
    return {k: identity("binding/" + k + ".py") for k in ("involution", "transpose", "transpose_pilot")}


def plan():
    trials = {}
    for b in SIZES:
        for v in VIEWS:
            p = ROOT / f"pilot-{b}-{v}.json"
            trial = load(p)
            assert trial["code"].items() <= code().items() and trial["training_only"]
            trials[p.name] = identity(str(p))
    return dict(
        primary=hashof(design()),
        program=code(),
        trial=trials,
        names={str(b): methods(b) for b in SIZES},
        batch=BATCH,
        view=VIEW,
        conditions=list(CONDITIONS),
    )


def register():
    p = ROOT / "design.json"
    if not p.exists():
        assert not any((ROOT / "test").rglob("*.json"))
    obj = plan()
    commit(p, obj)
    print("separate extension", hashof(obj), flush=True)


def eligible(b, part, run):
    assert part in ("test", "dev")
    attest(str(b))
    if part == "test":
        obj = load(ROOT / "design.json")
        assert obj == plan()
        base = validate(b, "core")
        for name in run:
            assert weights(name) == base["weights"][name]
    return {name: weights(name) for name in run}


def inputs(part, c):
    rows = material(part, c)
    docs = [visible(r, c) for r in rows[::2]]
    assert docs == [visible(r, c) for r in rows[1::2]]
    return rows, docs


def run(b, part, cases, learners):
    trial = eligible(b, part, learners)
    engine = None
    for name in learners:
        for c in cases:
            dest = filename(b, part, name, c)
            rows, docs = inputs(part, c)
            tag = dict(
                size=b,
                name=name,
                split=part,
                condition=c,
                code=code(),
                view=VIEW,
                batch=BATCH,
                model=model(b),
                inputs=hashof([asdict(d) for d in docs]),
                weights=trial[name],
            )
            if dest.exists():
                saved = load(dest)
                assert saved["tag"] == tag
                assert len(saved["rows"]) == len(docs)
                print("complete", name, part, c, flush=True)
                continue
            if engine is None:
                engine = Reader(b, batch=BATCH)
            if name != engine.label:
                engine.set_weights(name)
            now = time.monotonic()
            data = read(engine, docs, VIEW)
            elapsed = time.monotonic() - now
            meta = dict(tag=tag, hardware=engine.placement, seconds=elapsed)
            commit(dest, data | meta)
            print(
                name,
                part,
                c,
                len(docs),
                round(elapsed, 2),
                data["actual"]["tokens"] + data["alternate"]["tokens"],
                grade(rows, data["rows"]) if part == "dev" else "sealed",
                flush=True,
            )


def finish(b):
    allowed = eligible(b, "test", methods(b))
    files = {}
    for name, c in itertools.product(methods(b), CONDITIONS):
        p = filename(b, "test", name, c)
        obj = load(p)
        meta = obj["tag"]
        _rows, docs = inputs("test", c)
        assert meta["code"] == code() and meta["weights"] == allowed[name] and meta["condition"] == c
        assert meta["split"] == "test" and meta["name"] == name and meta["inputs"] == hashof([asdict(d) for d in docs])
        assert len(obj["rows"]) == len(docs)
        files[str(p)] = identity(str(p))
    commit(ROOT / f"complete-{b}.json", dict(design=hashof(plan()), outputs=files))
    print("verified", b, len(files), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("register", "dev", "test", "verify"))
    cli.add_argument("b", nargs="?", type=int, choices=SIZES)
    cli.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    cli.add_argument("--trials", nargs="+", type=int, choices=TRIALS, default=TRIALS)
    cli.add_argument("--trained", action="store_true")
    a = cli.parse_args()
    if a.action == "register":
        register()
    elif a.action == "verify":
        finish(a.b)
    else:
        names = [
            m
            for m in methods(a.b)
            if (m.startswith("frozen") and not a.trained)
            or (not m.startswith("frozen") and int(m.split("-")[-1]) in a.trials)
        ]
        run(a.b, a.action, a.conditions, names)
