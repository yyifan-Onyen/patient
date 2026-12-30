"""Score social plans using releases and truly new schedule exchanges."""

import time
from argparse import ArgumentParser

import numpy as np

from . import multi_source as d
from . import title_count as c
from . import title_reader as r
from . import title_swap as e
from .freeze import commit, hashof, load

REPS = 20000
SEED = 618039
ESTIMAND = "First"
BASELINES = ("Last", "Any", "Calendar lexicon", "Visible", "Collision", r.SAME, r.TOTALS, r.DS, r.GRID)
ENDPOINTS = ("unmodified", "switch", "retain")
COMPONENTS = (*ENDPOINTS, "same-votes", "same-row", "different-votes", "all-pairs")
RESULT = r.HOME / "report"


def intervals(targets):
    names = list(targets)
    top = np.stack([targets[k][0] for k in names], axis=1).astype(float)
    low = np.stack([targets[k][1] for k in names], axis=1).astype(float)
    n = len(top)
    assert low.shape == top.shape and (abs(top) <= low).all() and (low.sum(0) > 0).all()
    point = top.sum(0) / low.sum(0)
    rng = np.random.default_rng(SEED + n)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), REPS)
    den = weights @ low
    keep = (den > 0).all(1)
    z = (weights[keep] @ top) / den[keep]
    assert len(z) > 0.95 * REPS
    sd = z.std(0, ddof=1)
    active = sd > 1.0e-11
    if np.any(active):
        residual = np.abs(z[:, active] - point[active]) / sd[active]
        cutoff = np.quantile(residual.max(1), 0.95, method="higher")
    else:
        cutoff = 0.0
    rows = {}
    for j, k in enumerate(names):
        ci = np.clip(point[j] + np.array([-1.0, 1.0]) * cutoff * sd[j], -1.0, 1.0).tolist() if active[j] else None
        rows[k] = dict(
            percentage=float(100 * point[j]),
            sd=float(100 * sd[j]),
            interval=None if ci is None else [100 * v for v in ci],
            counts=int(low[:, j].sum()),
            effective=int(np.sum(low[:, j] > 0)),
        )
    return dict(methods=rows, reps=REPS, components=n, skipped=int((~keep).sum()), critical=float(cutoff))


def released(stamp):
    a = d.resources()
    arrays = {k: [] for k in r.ARMS}
    scores = []
    for slot in range(-4, 0):
        info = r.record(slot, stamp)
        assert hashof(info["inputs"]) == hashof(r.make(slot)[1])
        s = info["source"]
        y = np.asarray([a.label(s, p) for p in a.ids["test"]])
        base = np.asarray(load(r.old.predict.dest(s, r.SAME))["answers"]["pred"])
        assert y.shape == base.shape == (120, 18)
        hybrid = base.copy()
        hybrid[:, c.J] = np.asarray(info["outputs"][ESTIMAND])
        for k, v in arrays.items():
            v.append(np.array(info["outputs"][k]) == y[:, c.J])
        ref = hybrid == y
        prior = base == y
        scores.append((ref, prior))
    hits = {k: np.stack(v) for k, v in arrays.items()}
    assert np.array_equal(hits["First"], hits["Calendar lexicon"]) or any(
        c.learn(s)["calendar"] != c.learn(s)["keep"] for s in d.SEEDS
    )
    assert np.array_equal(hits["Visible"], hits["With calendar"])
    hybrid, original = np.stack(scores).transpose(1, 0, 2, 3)
    assert original.sum() == 7524
    assert np.array_equal(hybrid[:, :, c.J], hits[ESTIMAND])
    delta = hybrid.astype(int) - original
    names = {b: ((hits[ESTIMAND].astype(int) - hits[b]).sum((0, 2)), np.full(120, 8)) for b in BASELINES}
    names["full"] = (delta.sum((0, 2)), np.full(120, 72))
    return dict(
        methods={k: v.sum((0, 1)).tolist() for k, v in hits.items()},
        intervals=intervals(names),
        before=original.sum(2).sum(1).tolist(),
        after=hybrid.sum(2).sum(1).tolist(),
        repaired=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        counts=int(hybrid.size),
        mixed=hashof(hybrid.tolist()),
        form=hashof({k: v.tolist() for k, v in hits.items()}),
    )


def effects(labels, pred, active, identical, same_row):
    assert labels.shape == (e.N, 2, 2)
    assert set(pred) == set(r.ARMS)
    assert active.shape == identical.shape == (e.N,)
    change = labels[:, 0] != labels[:, 1]
    ok = np.repeat(active[:, None], 2, axis=1)
    assert not np.any(change & ~ok)
    assert np.all(same_row[identical])
    domains = dict(
        unmodified=np.ones_like(change),
        switch=change,
        retain=ok & ~change,
        **{
            "same-votes": change & identical[:, None],
            "same-row": change & same_row,
            "different-votes": change & ~identical[:, None],
            "all-pairs": ok,
        },
    )
    assert tuple(domains) == COMPONENTS
    n = np.zeros((len(r.ARMS), len(domains), 2, 2), int)
    for j, label in enumerate(r.ARMS):
        answer = pred[label]
        assert answer.shape == labels.shape
        if label in (r.DS, r.GRID):
            assert np.all(answer[:, 0][identical] == answer[:, 1][identical])
        correct = answer == labels
        for k, (name, mask) in enumerate(domains.items()):
            hit = correct[:, 0] if name == "unmodified" else correct.all(1)
            n[j, k, :, 0] = (hit & mask).sum(0)
            n[j, k, :, 1] = mask.sum(0)
    for name in (r.GRID, r.DS):
        assert not n[r.ARMS.index(name), COMPONENTS.index("same-votes"), :, 0].any()
    return n


def path(slot):
    return RESULT / f"counts-{slot}.json"


def assess(slot, stamp, tag):
    tic = time.monotonic()
    if not path(slot).exists():
        rec = r.record(slot, stamp)
        docs, info, inv, target = e.batch(slot, score=True)
        assert hashof(info) == hashof(rec["inputs"])
        y = target[:, :, c.J]
        z = {k: np.array(v)[inv].reshape(e.N, 2, 2) for k, v in rec["outputs"].items()}
        grid = np.array(d.encode([x[1] for x in docs]))[inv].reshape(e.N, 2, 18, 5)
        same = (grid[:, 0] == grid[:, 1]).all(2)
        valid = np.array([q["swap"] is not None for q in info["checks"]])
        equal = np.array([q["same_grid"] for q in info["checks"]])
        assert not np.any(equal & ~same.all(1))
        obs = effects(y, z, valid, equal, same[:, c.J])
        out = dict(
            seal=tag,
            slot=slot,
            input_id=hashof(rec),
            valid=int(valid.sum()),
            exact=int(np.sum(valid & equal)),
            encoded=int(np.sum(valid & same.all(1))),
            labels=y.tolist(),
            prediction_index=inv.tolist(),
            counts=obs.tolist(),
        )
        commit(path(slot), out)
    item = load(path(slot))
    assert item["slot"] == slot and item["seal"] == tag
    print("checked", slot, item["valid"], item["exact"], round(time.monotonic() - tic, 2), flush=True)


def aggregate(cube):
    assert cube.shape == (e.BATCHES, len(r.ARMS), len(COMPONENTS), 2, 2)
    assert (cube >= 0).all() and np.all(cube[..., 0] <= cube[..., 1])
    assert (cube[..., 1] == cube[:, :1, :, :, 1]).all()
    totals = cube.sum(axis=0)
    point = {}
    for j, name in enumerate(r.ARMS):
        obj = {}
        for k, analysis in enumerate(COMPONENTS):
            hits, count = totals[j, k].sum(0)
            obj[analysis] = dict(
                hits=int(hits),
                n=int(count),
                by_question=totals[j, k].tolist(),
                percentage=None if count == 0 else float(100 * hits / count),
            )
        point[name] = obj
    comparisons = {}
    for k in BASELINES:
        for metric in ENDPOINTS:
            num = cube[:, :, COMPONENTS.index(metric)].sum(2)
            delta = num[:, r.ARMS.index(ESTIMAND), 0] - num[:, r.ARMS.index(k), 0]
            comparisons[k + "/" + metric] = delta, num[:, 0, 1]
    return dict(methods=point, intervals=intervals(comparisons))


def combine(stamp, tag):
    groups = []
    for slot in range(e.BATCHES):
        item = load(path(slot))
        assert item["slot"] == slot and item["seal"] == tag
        assert item["input_id"] == hashof(r.record(slot, stamp))
        groups.append(item)
    result = aggregate(np.array([x["counts"] for x in groups]))
    fixed = released(stamp)
    out = dict(
        stamp=stamp,
        predictions=tag,
        observations=hashof(groups),
        old=fixed,
        new=result,
        counts={key: sum(q[key] for q in groups) for key in ("valid", "exact", "encoded")},
    )
    commit(RESULT / (hashof(out) + ".json"), out)
    print(hashof(out), out["counts"], "before", fixed["before"], "after", fixed["after"])
    print("Published", fixed["methods"])
    for k, values in result["methods"].items():
        print(k, *(round(values[n]["percentage"], 3) if values[n]["n"] else "-" for n in COMPONENTS))
    for key in (r.SAME, r.DS, "Collision", "Any"):
        print(key, result["intervals"]["methods"][key + "/switch"])


if __name__ == "__main__":
    from .title_plan import sealed, verify

    p = ArgumentParser()
    p.add_argument("phase", choices=("check", "combine"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.start < args.stride <= 16
    stamp, tag = verify(), sealed()
    if args.phase == "check":
        for slot in range(args.start, e.BATCHES, args.stride):
            assess(slot, stamp, tag)
    else:
        combine(stamp, tag)
