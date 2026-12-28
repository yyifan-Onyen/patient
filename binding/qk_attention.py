"""Development-only choice of a feature map. Separate from the primary study.

Every transform works on just one list of words, and never uses a label.
To retain the controls, apply the same function independently to the
requested and uninformative prompts before taking a difference.
"""

import argparse
import itertools
import time
from functools import lru_cache

import numpy as np

from . import qk_loss as opt
from . import qk_pilot as base
from . import qk_read as feat
from .assessment import identity
from .freeze import commit, hashof, load

CANDIDATES = ("plain", "rotary", "difference", "change")
TRANSFORMS = ("raw", "unit", "prob")
RATES = (0.1, 0.01, 0.001)
HOME = feat.ROOT / "scales"


def rescale(x, lengths, transform):
    """Standardize or normalize inside the candidates for *one history*."""
    assert transform in TRANSFORMS and x.ndim == 2
    if transform == "raw":
        return x
    assert np.all(lengths >= 2) and sum(lengths) == len(x)
    out = np.empty_like(x)
    off = 0
    for n in lengths:
        chunk = x[off : off + n]
        if transform == "unit":
            z = chunk - chunk.mean(axis=0, keepdims=True)
            out[off : off + n] = z / np.sqrt(np.square(z).mean(axis=0, keepdims=True) + 1.0e-4)
        elif transform == "prob":
            z = np.exp(chunk - chunk.max(axis=0, keepdims=True))
            out[off : off + n] = z / z.sum(axis=0, keepdims=True)
        off += n
    assert np.isfinite(out).all()
    return out


def features(raw, lengths, form, transform):
    """No component ever sees a second history or any fitting label."""
    if transform == "raw":
        return opt.view(raw, form)
    assert form in (*CANDIDATES, "neutral", "rot-neutral")
    rotary = int(form in ("rotary", "change", "rot-neutral"))

    def extract(index):
        values = np.array(raw[:, index, :, rotary], dtype=np.float32, order="C", copy=True)
        return rescale(values.reshape(len(raw), -1), lengths, transform)

    if form in ("neutral", "rot-neutral"):
        return extract(1)
    val = extract(0)
    if form in ("difference", "change"):
        val -= extract(1)
    return val


@lru_cache(None)
def part(b, backend, split, condition):
    rows = None
    if split == "train":
        docs = feat.documents("train", "main")
    else:
        assert split == "dev"
        rows, docs = base.inputs(split, condition)
    x, info = feat.inspect(b, backend, split, condition, docs)
    return x, np.array(info["lengths"]), docs, rows, info["sha"]


def fit(b, backend, form, transform, rates, conditions):
    x, lengths, docs, _, sha = part(b, backend, "train", "main")
    ev = opt.certified(b, 27, docs)
    train = features(x, lengths, form, transform)
    params = {}
    stats = {}
    start = time.monotonic()
    des = opt.design(train, lengths, ev)
    groups = opt.grouping(ev, lengths, "individual", 27)
    for reg in rates:
        p, z = opt.solve(des, groups, "individual", reg)
        params[str(reg)] = p
        stats[str(reg)] = dict(hyper=z, train=base.assess(train @ p, lengths, ev))
    del des, train
    print("Tuning", b, form, transform, "sec", round(time.monotonic() - start, 1), flush=True)
    for c in conditions:
        raw, lens, seen, rows, source = part(b, backend, "dev", c)
        dev = features(raw, lens, form, transform)
        preds = base.answers(seen, lens, {k: dev @ v for k, v in params.items()})
        scores = {k: base.grade(rows, z) for k, z in preds.items()}
        for rate, out in scores.items():
            tag = dict(
                program=identity(__file__),
                spec=base.spec(),
                size=b,
                trial=27,
                split="dev",
                backend=backend,
                form=form,
                transform=transform,
                reg=rate,
                inputs=[sha, source],
                observed=hashof(rows),
                evidence=ev.metadata,
            )
            doc = dict(tag=tag, stats=stats[rate], out=out)
            path = HOME / backend / str(b) / c / f"{form}-{transform}-{rate}.json"
            commit(path, doc)
        print(b, form, transform, c, [sum(y["joint"]) for y in scores.values()], len(rows) // 4, flush=True)
        del dev


def report(sizes, backend, conditions):
    rows = []
    for f, scale, rate in itertools.product(CANDIDATES, TRANSFORMS, RATES):
        values = []
        for b, c in itertools.product(sizes, conditions):
            path = HOME / backend / str(b) / c / f"{f}-{scale}-{rate}.json"
            d = load(path)
            assert d["tag"]["program"] == identity(__file__) and d["tag"]["spec"] == base.spec()
            values.append(np.mean(d["out"]["joint"]))
        rows.append((np.mean(values), f, scale, rate, values))
    for val, form, scale, reg, m in sorted(rows, reverse=True):
        print(form, scale, reg, round(100 * val, 2), [round(100 * x, 2) for x in m])


def check():
    rng = np.random.default_rng(713)
    x = rng.uniform(-5, 5, (26, 2, 3, 2, 36, 32)).astype(np.float16)
    lengths = np.array([4, 6, 9, 7])
    for f, s in itertools.product(CANDIDATES, TRANSFORMS):
        cur = features(x, lengths, f, s)
        assert np.array_equal(
            cur,
            np.vstack(
                [
                    features(z, np.array([n]), f, s)
                    for z, n in zip(np.split(x, np.cumsum(lengths)[:-1]), lengths, strict=True)
                ]
            ),
        )
        assert cur.shape == (len(x), 3456)
        if s == "prob":
            for z in np.split(cur, np.cumsum(lengths)[:-1]):
                assert np.allclose(z.sum(axis=0), 1.0 if f in ("plain", "rotary") else 0.0, atol=1.0e-6)
    print("extraction is input-local for", len(CANDIDATES) * len(TRANSFORMS), "maps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("fit", "report", "check"))
    p.add_argument("--sizes", type=int, nargs="+", choices=feat.SIZES, default=feat.SIZES)
    p.add_argument("--forms", nargs="+", choices=CANDIDATES, default=CANDIDATES)
    p.add_argument("--scales", nargs="+", choices=TRANSFORMS, default=TRANSFORMS)
    p.add_argument("--rates", type=float, nargs="+", choices=RATES, default=RATES)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--conditions", nargs="+", choices=feat.CONDITIONS, default=feat.CONDITIONS)
    a = p.parse_args()
    if a.mode == "check":
        check()
    if a.mode == "fit":
        for b, f, s in itertools.product(a.sizes, a.forms, a.scales):
            fit(b, a.backend, f, s, a.rates, a.conditions)
    if a.mode == "report":
        report(a.sizes, a.backend, a.conditions)
