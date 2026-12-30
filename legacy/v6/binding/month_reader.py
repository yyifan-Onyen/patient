"""Transport locked calendar and vote readers without using new labels.

One call may bundle many observations. No feature or gate is fitted on
those observations. We permute histories and check single-row inference.
"""

import argparse
import time

import numpy as np

from . import month_cohort as env
from . import multi_daily as md
from . import multi_diary as parser
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_plan as plan
from . import multi_predict as predict
from . import multi_reference as reference
from . import multi_source as d
from .freeze import commit, hashof, load

GRID = model.ATOMS + "-direct"
DS = "DSNBF-direct"
CAL = (model.PRIMARY, model.MARGINAL, *model.random_maps())
ARMS = (*CAL, GRID, DS)
OUT = d.RUN / "repeat-month"


def doc(pred, keep):
    assert pred.ndim == keep.ndim == 2 and pred.shape == keep.shape and pred.shape[1] == d.NQ
    assert np.all((pred >= 0) & (pred < np.array(d.WIDTHS))) and keep.dtype == bool
    return dict(pred=pred.tolist(), keep=keep.tolist())


def cutoffs(s):
    seal = plan.verify()
    bank = load(predict.OUT / s / "receipt.json")
    cuts = {}
    for name in (*CAL, GRID):
        rec = load(predict.dest(s, name))
        assert rec["stamp"] == seal and hashof(rec) == bank[name] and rec["method"] == name
        # No observations or test scores from the released study are reused.
        cuts[name] = float(rec["answers"]["extra"]["cut"])
    return cuts


def daily(s, which, texts, cuts):
    train = md.cards(s, "train")
    y = d.public(s, "train")[1]
    rows = [parser.parse(text) for text in texts]
    for name in which:
        assert name in CAL
        p, _ = model.from_diaries(train, y, rows, name)
        yield name, doc(p.argmax(-1), model.accept(p, cuts[name]))


def votes(s, nodes, cuts):
    x, y, z = mk.training(s)
    u = d.encode(nodes)
    p = model.from_atoms(x, y, z, u)
    yield GRID, doc(p.argmax(-1), model.accept(p, cuts[GRID], u))
    q, keep, _ = reference.answers(reference.restore(s), nodes)
    yield DS, doc(q, keep)


def evaluate(s, data, methods=CAL):
    # No diary reader sees a vote. No vote reader sees text. Neither
    # has access to generation indices or correspondence between months.
    texts, nodes = zip(*data, strict=True)
    cuts = cutoffs(s)
    out = dict(votes(s, list(nodes), cuts))
    out.update(dict(daily(s, methods, list(texts), cuts)))
    return out


def test(s):
    tic = time.monotonic()
    a = d.resources()
    order = np.random.default_rng(761).permutation(120)
    docs = [(md.visible(a, s, j), a.direct(s, j)) for j in a.ids["test"]]
    # Replay the original outputs on deidentified inputs, no held-out labels.
    out = evaluate(s, [docs[k] for k in order])
    assert set(out) == set(ARMS)
    for name, q in out.items():
        old = load(predict.dest(s, name))["answers"]
        for f, values in q.items():
            assert np.array_equal(np.array(old[f])[order], values), (name, f)
    print(s, "replay", len(out), round(time.monotonic() - tic, 2), flush=True)
    one = evaluate(s, [docs[order[73]]], CAL[:3])
    for name, v in one.items():
        assert all(out[name][f][73] == v[f][0] for f in v)
    print(s, "independent", len(one), "time", round(time.monotonic() - tic, 2), flush=True)


def path(b):
    return OUT / "predictions" / f"{b:02}.json"


def record(b, stamp):
    rec = load(path(b))
    assert rec["stamp"] == stamp and rec["batch"] == b and rec["archive"] == env.fit(b)
    assert len(rec["outputs"]) == len(ARMS) and set(rec["outputs"]) == set(ARMS)
    for v in rec["outputs"].values():
        assert doc(np.array(v["pred"]), np.array(v["keep"])) == v and len(v["pred"]) == 4 * env.N
    return rec


def forecast(b, stamp):
    tic = time.monotonic()
    if path(b).is_file():
        print("verified", b, hashof(record(b, stamp)), flush=True)
        return
    s = env.fit(b)
    rows, notes = env.generated(b)
    print("inputs", b, round(time.monotonic() - tic, 2), hashof(notes), flush=True)
    predictions = evaluate(s, rows)
    commit(path(b), dict(batch=b, archive=s, stamp=stamp, stored=notes, outputs=predictions))
    print("completed", b, hashof(record(b, stamp)), round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("test", "predict"))
    arg.add_argument("--old", choices=d.SEEDS, default=d.SEEDS[0])
    arg.add_argument("--start", type=int, default=0)
    arg.add_argument("--stride", type=int, default=1)
    args = arg.parse_args()
    if args.action == "test":
        test(args.old)
    else:
        from .month_plan import verify

        assert 0 <= args.start < env.BATCHES and 1 <= args.stride <= env.BATCHES
        stamp = verify()
        for n in range(args.start, env.BATCHES, args.stride):
            forecast(n, stamp)
