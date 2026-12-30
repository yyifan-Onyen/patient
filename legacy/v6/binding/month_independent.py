"""Independent re-count by question, after the pooled result was available.

This audit reads frozen predictions only. It reconstructs the row order by
scatter and uses a disjoint truth-pattern partition. It never invokes the
original month_estimate reduction or a new labeler.
"""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from . import month_reader as reader
from . import multi_model as model
from . import multi_plan as base
from . import multi_source as public
from .freeze import commit, hashof, load

RESULT = "1bf80fd9ff4aee58a278d73d8c5b90274e8dc056ab97e24ccc952e5dfb36efa1"
PRIMARY = model.PRIMARY
RANDOM = base.PERMUTED
NAMES = (PRIMARY, RANDOM, model.MARGINAL, reader.GRID, reader.DS)
EXACT = (PRIMARY, *model.random_maps(), model.MARGINAL, reader.GRID, reader.DS)
INDEX = ("accuracy", "four", "stable", "other", "all_sets", "flip", "invariant", "kept", "correct_kept")
ROOT = reader.OUT


def reorder(arr, order):
    dst = np.empty_like(arr)
    dst[:, order, :] = arr
    return dst.reshape(len(arr), 120, 4, 18)


def verify_batch(i, meta, original):
    key = f"{i:02}.json"
    answers = load(ROOT / "scored" / key)
    contract = load(ROOT / "predictions" / key)
    assert hashof(answers) == original["scoring"][i]
    assert hashof(contract) == meta["receipts"][i] and contract["batch"] == i
    assert contract["stamp"] == meta["plan"] and answers["outputs"] == hashof(meta)
    order = np.random.default_rng(90000 + i).permutation(480)
    assert hashof(order.tolist()) == contract["stored"]["order"]
    y = np.array(answers["gold"], np.int8).reshape(1, 120, 4, 18)
    outputs = contract["outputs"]
    assert len(EXACT) == 36 and set(outputs) == set(EXACT)
    pred = reorder(np.asarray([outputs[m]["pred"] for m in EXACT], dtype=np.int8), order)
    kept = reorder(np.asarray([outputs[m]["keep"] for m in EXACT], dtype=bool), order)
    right = pred == y
    a, b, c, d = np.moveaxis(y, 2, 0)
    full = np.sum(right, 2) == 4
    changed = (a == b) & (c == d) & (a != d)
    fixed = (a == b) & (b == c) & (c == d)
    varying = (a != b) | (c != d)
    assert np.all(changed.astype(int) + fixed + varying == 1)
    pair_ok = right[:, :, :2] & right[:, :, 2:]
    move = y[:, :, :2] != y[:, :, 2:]

    def counts(hit, mask):
        return np.stack(
            [v.sum(tuple(range(1, v.ndim - 1))) for v in (hit & mask, np.broadcast_to(mask, hit.shape))], axis=-1
        )

    always = np.asarray(True)
    pieces = [
        counts(right, always),
        counts(full, changed),
        counts(full, fixed),
        counts(full, varying),
        counts(full, always),
        counts(pair_ok, move),
        counts(pair_ok, ~move),
        counts(kept, always),
        counts(right, kept),
    ]
    return np.stack(pieces, axis=1)


def omit(table):
    # All single and pair deletions, without picking a model per subset.
    # Aggregate over surviving observations or weight questions equally.
    answer = []
    for k in (0, 1, 2):
        for cut in combinations(range(18), k):
            included = np.ones(18, bool)
            included[list(cut)] = False
            z = table[included]
            n = z[:, 1].sum()
            assert n > 0
            v = z[z[:, 1] > 0]
            answer.append(
                dict(drop=list(cut), pooled=float(z[:, 0].sum() / n), macro=float((v[:, 0] / v[:, 1]).mean()))
            )
    return answer


def run():
    orig = load(ROOT / "results.json")
    assert hashof(orig) == RESULT
    meta = load(ROOT / "outputs.json")
    assert hashof(meta) == orig["outputs"]
    new = []
    for i in range(64):
        new.append(verify_batch(i, meta, orig))
        if i % 16 == 15:
            print("restored", i + 1, flush=True)
    cum = np.asarray(new).sum(axis=0)
    entries = np.stack([cum[0], cum[1:33].mean(0), *cum[33:]])
    assert entries.shape == (5, len(INDEX), 18, 2)
    assert np.all(entries[:, :7, :, -1] == entries[0, :7, :, -1])
    for j, m in enumerate(NAMES):
        vals = orig["scores"]["overall"][m]
        for h, q in enumerate(INDEX):
            if q == "other":
                continue
            est = entries[j, h].sum(0)
            want = [vals[q][k] for k in ("num", "den")]
            np.testing.assert_array_equal(est, want)
    by = {}
    for k, q in enumerate(INDEX[:7]):
        delta = entries[0, k].copy()
        delta[:, 0] -= entries[1, k, :, 0]
        by[q] = omit(delta)
    report = dict(
        result=RESULT,
        code=hashof(Path(__file__).read_text()),
        methods=NAMES,
        questions=public.QUESTIONS,
        metrics=INDEX,
        counts=entries.tolist(),
        excluding=by,
    )
    commit(ROOT / "question-audit.json", report)
    with (ROOT / "questions.csv").open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["method", "outcome", "question", "count", "of", "rate"])
        for a, m in enumerate(NAMES):
            for b, name in enumerate(INDEX):
                for c, q in enumerate(public.QUESTIONS):
                    x, y = entries[a, b, c]
                    rows.writerow([m, name, q, x, y, x / y if y else ""])
    for k in ("accuracy", "four"):
        for h in (0, 1, 2):
            rows = [v for v in by[k] if len(v["drop"]) == h]
            print(k, h, "min and max", min(rows, key=lambda v: v["pooled"]), max(rows, key=lambda v: v["pooled"]))
    print(hashof(report))


if __name__ == "__main__":
    run()
