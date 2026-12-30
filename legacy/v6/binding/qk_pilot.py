"""Train-only linear readouts and out-of-sample predictions from visible words.

The development pilot is separate from the later study. No evaluation
target, condition identifier or history pairing enters the predictor.
"""

import argparse
import os
import time

import numpy as np

from . import qk_loss as fit
from . import qk_read as reading
from .assessment import TRIALS, identity
from .freeze import commit, hashof, load
from .transpose import inputs

PILOT = reading.ROOT / "pilot"
DEFAULT = fit.VIEWS[:-1]
CODE = ("qk_pilot", "qk_loss", "propagate", "assessment", "curriculum", "freeze")


def spec():
    return dict(
        reader=reading.core(),
        fit={k: identity(f"binding/{k}.py") for k in CODE},
        models=list(fit.METHODS),
        regularization=fit.REG,
        families=list(fit.VIEWS),
    )


def address(root, backend, b, t, form):
    path = root / backend / str(b) / str(t) / form
    return path.with_suffix(".json"), path.with_suffix(".npz")


def offset_max(x, lens):
    assert x.ndim == 1 and len(x) == sum(lens)
    return np.asarray([int(np.argmax(w)) for w in np.split(x, np.cumsum(lens)[:-1])])


def assess(s, lens, ev):
    # Evaluate scores on all supported histories and complete pairs.
    good = offset_max(s, lens)[ev.ids] == ev.targets
    solved = dict(zip(ev.ids, good, strict=True))
    linked = sum(bool(solved[i] and solved[j]) for i, j in ev.pairs)
    off = np.cumsum(lens) - lens
    match = {}
    for i, j in zip(ev.ids, ev.targets, strict=True):
        logits = s[off[i] : off[i] + lens[i]]
        match[i] = np.logaddexp.reduce(np.delete(logits, j) - logits[j])
    checks = fit.concordance([[match[i], match[j]] for i, j in ev.pairs])
    return dict(correct=int(good.sum()), supported=len(good), solved=linked, pairs=len(ev.pairs), concordance=checks)


def learn(matrix, lens, ev, t, methods=fit.METHODS, reg=fit.REG, single=True):
    readers = {}
    stats = {}
    if single:
        w, z = fit.top_head(matrix, lens, ev)
        readers["head"] = w
        stats["head"] = dict(hyper=z, train=assess(matrix @ w, lens, ev))
    design = fit.design(matrix, lens, ev)
    for name in methods:
        g = fit.grouping(ev, lens, name, t)
        w, z = fit.solve(design, g, name, reg)
        readers[name] = w
        stats[name] = dict(hyper=z, train=assess(matrix @ w, lens, ev))
    return readers, stats


def fit_all(b, trials, forms, backend, root):
    docs = reading.documents("train", "main")
    arr, info = reading.inspect(b, backend, "train", "main", docs)
    lens = np.array(info["lengths"])
    evs = {t: fit.certified(b, t, docs) for t in trials}
    program = spec()
    for form in forms:
        matrix = fit.view(arr, form)
        assert len(matrix) == lens.sum()
        for t in trials:
            ev = evs[t]
            doc, params = address(root, backend, b, t, form)
            tag = dict(
                spec=program, size=b, trial=t, view=form, observation=info["sha"], survey=ev.metadata, backend=backend
            )
            if doc.exists():
                result = load(doc)
                assert result["tag"] == tag and identity(str(params)) == result["params"]
                print("verified", doc, flush=True)
                continue
            start = time.monotonic()
            readers, stats = learn(matrix, lens, ev, t, single=form != "stack")
            doc.parent.mkdir(parents=True, exist_ok=True)
            with params.open("xb") as out:
                np.savez(out, **readers)
            result = dict(
                tag=tag, stats=stats, params=identity(str(params)), wall=time.monotonic() - start, pid=os.getpid()
            )
            commit(doc, result)
            print(
                "fit",
                b,
                t,
                form,
                round(result["wall"], 3),
                ev.metadata["pairs"],
                [(k, x["train"]["solved"]) for k, x in stats.items()],
                flush=True,
            )
        del matrix


def fitted(root, backend, b, t, form):
    path, params = address(root, backend, b, t, form)
    report = load(path)
    assert report["tag"]["spec"] == spec() and report["params"] == identity(str(params))
    assert (b, t, form, backend) == tuple(report["tag"][k] for k in ("size", "trial", "view", "backend"))
    with np.load(params, allow_pickle=False) as f:
        contents = dict(f)
    assert set(contents) == set(report["stats"])
    for name, w in contents.items():
        r = report["stats"][name]["hyper"]
        if name == "head":
            assert (
                np.count_nonzero(w) == 1
                and w.max() == 1
                and (r["token"], r["layer"], r["head"]) == np.unravel_index(w.argmax(), (3, 36, 32))
            )
        else:
            assert hashof(w.tolist()) == r["weights"]
    return contents, report


def apply_scores(raw, form, readers):
    """Chunked scoring keeps the peak storage independent of the corpus size."""
    w = np.stack([v for v in readers.values()], axis=1)
    scores = np.concatenate([fit.view(raw[i : i + 1024], form) @ w for i in range(0, len(raw), 1024)])
    assert np.isfinite(scores).all()
    return dict(zip(readers, scores.T, strict=True))


def answers(docs, lens, scores):
    assert len(docs) == len(lens)
    names = [x.candidates() for x in docs]
    assert np.array_equal(lens, [len(x) for x in names])
    return {k: [v[i] for v, i in zip(names, offset_max(x, lens), strict=True)] for k, x in scores.items()}


def grade(rows, words):
    assert len(rows) == len(words) * 2 and len(rows) % 4 == 0
    good = []
    misses = []
    for r, y in zip(rows[::2], words, strict=True):
        good.append(int(r["target"] == y))
        misses.append(int(y not in r["choices"]))
    joint = [a * b for a, b in zip(good[::2], good[1::2], strict=True)]
    return dict(hit=good, outside=misses, joint=joint, pred=hashof(words))


def dev(b, trials, forms, backend, conditions):
    for c in conditions:
        rows, docs = inputs("dev", c)
        raw, meta = reading.inspect(b, backend, "dev", c, docs)
        lens = np.asarray(meta["lengths"])
        for form in forms:
            fits = {}
            for t in trials:
                params, _rep = fitted(PILOT, backend, b, t, form)
                fits.update({(t, name): x for name, x in params.items()})
            preds = answers(docs, lens, apply_scores(raw, form, fits))
            results = {f"{t}/{k}": grade(rows, z) for (t, k), z in preds.items()}
            summary = {n: sum(y["joint"]) for n, y in results.items()}
            doc = dict(
                rows=hashof(rows),
                features=meta["sha"],
                spec=spec(),
                out=results,
                params={f"{t}/{k}": hashof(w.tolist()) for (t, k), w in fits.items()},
            )
            commit(PILOT / backend / str(b) / "dev" / c / (form + "-" + "-".join(map(str, trials)) + ".json"), doc)
            print(b, c, form, "n", len(rows) // 4, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("fit", "dev"))
    p.add_argument("b", type=int, choices=reading.SIZES)
    p.add_argument("--backend", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--trials", type=int, nargs="+", choices=TRIALS, default=[27])
    p.add_argument("--forms", nargs="+", choices=fit.VIEWS, default=DEFAULT)
    p.add_argument("--conditions", nargs="+", choices=reading.CONDITIONS, default=reading.CONDITIONS)
    a = p.parse_args()
    if a.action == "fit":
        fit_all(a.b, a.trials, a.forms, a.backend, PILOT)
    else:
        dev(a.b, a.trials, a.forms, a.backend, a.conditions)
