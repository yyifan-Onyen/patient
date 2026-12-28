"""Fixed choices on both released and newly paired synthetic diaries."""

import time
from argparse import ArgumentParser
from dataclasses import replace

import numpy as np

from . import month_reader as old
from . import multi_source as d
from . import title_count as c
from . import title_swap as env
from .freeze import commit, hashof, load

HOME = d.RUN / "exchange-days"
PRED = HOME / "forecasts"
DS = old.DS
GRID = old.GRID
SAME = old.model.PRIMARY
TOTALS = old.model.MARGINAL
CONTROLS = (SAME, TOTALS, old.DS, old.GRID)
SHIFT = ("Collision", "With calendar")
ARMS = (*c.READERS, *SHIFT, *CONTROLS)


def blind(page, model):
    """Replace first names rejected by the training fit by retained titles.
    This is a controlled degradation at the input of the activity detector.
    The monthly question, calendar and intended dates remain unchanged.
    """
    bad = sorted(set(model["words"]) - set(model["keep"]))
    mapping = dict(zip(bad, model["keep"][: len(bad)], strict=True))
    reports = tuple((mapping.get(row[0], row[0]), *row[1:]) if row else () for row in page.reports)
    return replace(page, reports=reports)


def predict(seed, documents):
    # Each helper operates on one document, or uses only the original train parameters.
    texts, grid = zip(*documents, strict=True)
    cfg = c.learn(seed)
    keep = set(cfg["keep"])
    outputs = c.predict(seed, texts)
    altered = [blind(c.parse(text), cfg) for text in texts]
    outputs[SHIFT[0]] = np.asarray([c.read(q, keep, "First") for q in altered], int)
    outputs[SHIFT[1]] = np.asarray([c.read(q, keep, "Visible") for q in altered], int)
    # Identical to using the original visible reader, which ignores names.
    assert np.array_equal(outputs[SHIFT[1]], outputs["Visible"])
    ref = old.evaluate(seed, documents, methods=(SAME, TOTALS))
    for k in CONTROLS:
        outputs[k] = np.asarray(ref[k]["pred"])[:, c.J]
    ballots = np.array(d.encode(grid))
    assert ballots.shape == (len(texts), 18, 5)
    assert set(outputs) == set(ARMS)
    for q in outputs.values():
        assert q.shape == (len(texts), 2) and np.isin(q, (0, 1, 2, 3)).all()
    return {k: v.tolist() for k, v in outputs.items()}


def file(slot):
    assert -4 <= slot < env.BATCHES
    return PRED / f"batch-{slot}.json"


def source(slot):
    return d.SEEDS[slot % len(d.SEEDS)]


def make(slot):
    if slot >= 0:
        return env.batch(slot)
    a = d.resources()
    s = source(slot)
    inputs = [(old.md.visible(a, s, k), a.direct(s, k)) for k in a.ids["test"]]
    return inputs, dict(batch=slot, observations=hashof(inputs))


def record(slot, stamp):
    doc = load(file(slot))
    assert doc["study"] == stamp and doc["source"] == source(slot)
    assert doc["inputs"]["batch"] == slot and set(doc["outputs"]) == set(ARMS)
    for k, z in doc["outputs"].items():
        y = np.asarray(z)
        assert y.shape == (env.N * (1 + (slot >= 0)), 2) and np.isin(y, np.arange(4)).all()
        if slot < 0 and k in CONTROLS:
            original = load(old.predict.dest(source(slot), k))
            assert np.array_equal(y, np.asarray(original["answers"]["pred"])[:, c.J])
    return doc


def run(slot, stamp):
    start = time.monotonic()
    if not file(slot).exists():
        data, info = make(slot)
        print("inputs", slot, hashof(info), round(time.monotonic() - start, 2), flush=True)
        answers = predict(source(slot), data)
        commit(file(slot), dict(study=stamp, source=source(slot), inputs=info, outputs=answers))
    print("done", slot, hashof(record(slot, stamp)), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    from . import title_plan as lock

    ap = ArgumentParser()
    ap.add_argument("start", type=int)
    ap.add_argument("stride", type=int)
    args = ap.parse_args()
    assert 0 <= args.start < args.stride <= 16
    fixed = lock.verify()
    for index in range(-4 + args.start, env.BATCHES, args.stride):
        run(index, fixed)
