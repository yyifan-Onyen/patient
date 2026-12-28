"""Cross the training and reading backends for the development pilot only."""

import argparse
from collections import Counter

import numpy as np

from . import qk_study as q
from .assessment import identity
from .freeze import commit, hashof, load

BACKENDS = ("cuda", "cpu")
ROOT = q.ROOT / "rounding"


def terms(doc, survey, backend, size, condition, view):
    p = q.pilot.PILOT / backend / str(size) / "dev" / condition / f"{view}-{survey}.json"
    row = load(p)
    assert row["spec"] == q.pilot.spec() and row["features"] == doc["sha"]
    return row


def trials(b, c, view):
    t = q.BASE_TRIAL
    rows, docs = q.pilot.inputs("dev", c)
    before = {}
    products = {}
    versions = {}
    for train in BACKENDS:
        w, spec = q.pilot.fitted(q.pilot.PILOT, train, b, t, view)
        versions["weights/" + train] = spec["params"]
        before[train] = w
    for apply in BACKENDS:
        arr, meta = q.reader.inspect(b, apply, "dev", c, docs)
        lens = np.asarray(meta["lengths"])
        artifact = terms(meta, t, apply, b, c, view)
        versions["features/" + apply] = meta["sha"]
        assert artifact["rows"] == hashof(rows)
        for train in BACKENDS:
            target = q.pilot.answers(docs, lens, q.pilot.apply_scores(arr, view, before[train]))
            for k, preds in target.items():
                result = q.pilot.grade(rows, preds)
                if train == apply:
                    assert result == artifact["out"][f"{t}/{k}"]
                products[k, train, apply] = preds, np.asarray(result["hit"]), np.asarray(result["joint"])
    metrics = {}
    for k in before["cuda"]:
        r, h, j = products[k, "cuda", "cuda"]
        for (name, train, execute), rec in products.items():
            if name != k:
                continue
            observed, hit, joint = rec
            drop = j - joint
            metrics[f"{k}/{train}/{execute}"] = dict(
                words=len(r),
                changed=sum(a != z for a, z in zip(r, observed, strict=True)),
                episodes=len(j),
                decisions=int(np.sum(h != hit)),
                joint=int(joint.sum()),
                joint0=int(j.sum()),
                lost=int((drop == 1).sum()),
                new=int((drop == -1).sum()),
                changed_j=int(np.sum(j != joint)),
                prediction=hashof(observed),
            )
    return dict(versions=versions, metrics=metrics)


def summarize(views):
    summaries = {}
    for b in q.SIZES:
        for c in q.ORDER:
            for view in views:
                key = f"{b}/{c}/{view}"
                case = trials(b, c, view)
                summaries[key] = case
                if view == q.MAIN:
                    row = case["metrics"]["linked/cpu/cpu"]
                    print(key, row["changed"], row["words"], row["joint0"], row["joint"], flush=True)
    aggregate = {}
    for method in ("linked", "individual", "shuffle", "head"):
        for pair in ("cuda/cpu", "cpu/cuda", "cpu/cpu"):
            h = Counter()
            for value in summaries.values():
                data = value["metrics"].get(method + "/" + pair)
                if data:
                    h.update({k: v for k, v in data.items() if isinstance(v, int)})
            assert h["new"] + h["lost"] == h["changed_j"]
            assert h["joint0"] - h["lost"] + h["new"] == h["joint"]
            aggregate[method + "/" + pair] = dict(h)
            print(method, pair, h["changed"], h["words"], h["changed_j"], h["episodes"], h["new"] - h["lost"])
    doc = dict(plan=q.check(), script=identity(__file__), summaries=summaries, aggregate=aggregate)
    commit(ROOT / ("-".join(views) + ".json"), doc)
    print(hashof(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", nargs="+", choices=q.fit.VIEWS, default=list(q.fit.VIEWS))
    summarize(parser.parse_args().views)
