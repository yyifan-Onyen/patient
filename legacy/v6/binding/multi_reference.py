"""Use the pinned benchmark's original DSNBF and scoring routines."""

import argparse
import time

import numpy as np

from . import multi_source as m

# Resolve the official imports only after verifying both archives.
# isort: off
from survey2agent.extraction.atoms import ExtractedAtom
from survey2agent.methods import DSNBF, DSNBFSelective
from survey2agent.methods.base import SKIP_SENTINEL, MethodTrainingRecord, Prediction
from survey2agent.selective import metrics

# isort: on
from .assessment import identity
from .freeze import commit, hashof, load

BASE = m.RUN / "reference"


def material(grid):
    # Only the extraction is available. The reference prediction cache
    # keys must be unique per grid to avoid reusing the previous state.
    data = {q: dict(z) for q, z in grid.items()}
    return ExtractedAtom.from_json(dict(persona=hashof(data), extraction=data))


def teach(seed, split):
    source = m.resources()
    assert split in ("train", "calibration")
    x, y = m.public(seed, split)
    records = []
    for i, pid in enumerate(source.ids[split]):
        z = source.direct(seed, pid)
        assert m.index(z) == x[i].tolist()
        records.append(MethodTrainingRecord(material(z), m.answer_dict(y[i]), source.training_metadata[seed][pid]))
    return records


def results(pred, keep, truth):
    assert pred.shape == truth.shape == keep.shape and pred.shape[1:] == (m.NQ,)
    labels = []
    calls = []
    raw = []
    qids = []
    for i, row in enumerate(pred):
        for j, t in enumerate(row):
            ans = m.SPACES[j][t]
            labels.append(m.SPACES[j][truth[i, j]])
            qids.append(m.QUESTIONS[j])
            calls.append(Prediction(ans, False) if keep[i, j] else Prediction(SKIP_SENTINEL, True, raw_answer=ans))
            raw.append(Prediction(ans, False))
    values = dict(
        forced=metrics.forced_accuracy_macro(raw, labels, qids),
        coverage=metrics.coverage(calls),
        selective=metrics.selective_accuracy_macro(calls, labels, qids),
        micro=metrics.selective_accuracy_micro(calls, labels),
    )
    values["f05"] = metrics.f_beta_selective_macro(values["selective"], values["coverage"], values["forced"], beta=0.5)
    assert abs(values["forced"] - m.evaluate(pred, truth)) < 1e-12 and abs(values["coverage"] - keep.mean()) < 1e-12
    return values


def answers(stage, items):
    force = DSNBF()
    force.load_state_dict(stage.state_dict())
    pred = np.zeros((len(items), m.NQ), dtype=np.int16)
    keep = np.zeros_like(pred, dtype=bool)
    probs = []
    for ix, z in enumerate(items):
        atom = material(z)
        vec = []
        for j, q in enumerate(m.QUESTIONS):
            first = force.predict_one(atom, q)
            skip = stage.predict_one(atom, q)
            pred[ix, j] = m.SPACES[j].index(first.answer)
            keep[ix, j] = not skip.would_skip
            assert skip.would_skip or skip.answer == first.answer
            post = stage._combined_probs(q, dict(atom.extraction[q]))
            vec.append(
                [
                    post.get(label, 0.0) if label is not None else 0.0
                    for label in (*m.SPACES[j], *([None] * (4 - m.WIDTHS[j])))
                ]
            )
        probs.append(vec)
    p = np.array(probs)
    np.testing.assert_allclose(p.sum(-1), 1, atol=1.0e-7)
    assert np.array_equal(pred, p.argmax(2))
    return pred, keep, p


def restore(seed):
    r = load(BASE / (seed + ".json"))
    assert r["source"] == m.DATA and r["release"] == m.VERSION and r["method"] == identity(__file__)
    reader = DSNBFSelective()
    reader.load_state_dict(r["weights"])
    return reader


def fit(seed):
    tic = time.monotonic()
    model = DSNBFSelective()
    model.fit(teach(seed, "train"))
    print(seed, "fit", round(time.monotonic() - tic, 2), flush=True)
    model.calibrate(teach(seed, "calibration"))
    print(seed, "calibrated", round(time.monotonic() - tic, 2), flush=True)
    a = m.resources()
    nodes = [a.direct(seed, k) for k in a.ids["dev"]]
    _, truth = m.public(seed, "dev")
    pred, keep, p = answers(model, nodes)
    score = results(pred, keep, truth)
    doc = dict(
        source=m.DATA,
        release=m.VERSION,
        method=identity(__file__),
        weights=model.state_dict(),
        prediction=pred.tolist(),
        keep=keep.tolist(),
        scores=score,
        probs=p.tolist(),
    )
    path = BASE / (seed + ".json")
    commit(path, doc)
    check = restore(seed)
    reverse = answers(check, nodes[::-1])
    for r, t in zip(reverse, (pred, keep, p), strict=True):
        np.testing.assert_allclose(r, t[::-1], atol=1e-12)
    print(seed, "dev", {k: round(v, 4) for k, v in score.items()}, identity(str(path)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", default=list(m.SEEDS))
    args = parser.parse_args()
    assert set(args.seeds) <= set(m.SEEDS)
    for seed in args.seeds:
        fit(seed)
