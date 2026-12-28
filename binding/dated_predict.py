"""One edition of a text-only study plus two separate comparators on five votes.

No predictor accepts event tables, document indices or reference answers for
query rows. The only quantity fitted outside training is a margin cut, chosen
on calibration records with the published procedure. Float64 decisions are
saved separately from compressed float32 copies of probabilities.
"""

import argparse
from base64 import b64decode, b64encode
from dataclasses import replace
from functools import lru_cache
from time import monotonic
from zlib import compress, decompress

import numpy as np
import torch

from . import dated_cohort as cohort
from . import dated_control as control
from . import dated_fit as fit
from . import dated_meal as meal
from . import dated_month as full
from . import dated_read as rd
from . import diary_forest as forest
from . import multi_daily as daily
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_reference as ref
from . import multi_source as data
from .freeze import commit, hashof, load

LOCAL = "Local"
FIXED = "Offsets"
HARD = "Decide daily"
ANON = "Without names"
NOVEL = "Unseen names"
KERNEL = "Kernel plus"
TREES = "Forest plus"
REG = "Recalibrate"
MIX = "Average"
SAME = "Same dates"
RF = "Forest"
ET = "Extra trees"
REF = "DSNBF"
GRID = "Grid"
TEXT = (LOCAL, FIXED, HARD, ANON, NOVEL, KERNEL, TREES, REG, MIX, SAME, RF, ET)
ARMS = (*TEXT, REF, GRID)
LATENT = (LOCAL, FIXED, ANON, NOVEL)
ROOT = cohort.OUT / "estimates"


def pack(a):
    return b64encode(compress(np.ascontiguousarray(a).tobytes(), 2)).decode("ascii")


def read(x, shape, dtype):
    return np.frombuffer(decompress(b64decode(x, validate=True)), dtype=dtype).reshape(shape)


def calls(probs, keep, chosen=None):
    model.margin(probs)
    k = probs.argmax(-1)
    assert k.shape == keep.shape and keep.dtype == bool
    if chosen is not None:
        np.testing.assert_array_equal(k, chosen)
    return dict(pred=pack(k.astype("u1")), keep=pack(keep), prob=pack(probs.astype("<f4")))


def arrays(row, n):
    shape = (n, data.NQ)
    k = read(row["pred"], shape, "u1")
    g = read(row["keep"], shape, bool)
    p = read(row["prob"], (*shape, mk.KMAX), "<f4")
    assert (k < np.asarray(data.WIDTHS)).all()
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=2.0e-7)
    first = np.take_along_axis(p, k[:, :, None], axis=2)[:, :, 0]
    assert np.all(first == p.max(-1)) and (p[:, ~mk.MASK] == 0).all()
    return k, g, p


def stripped(page):
    """Intervene on name membership, preserving equality within one record.

    Equivalent to a locally injective rename into a new vocabulary at the
    input of Local. All quantities that describe occurrence are retained.
    """
    channels = dict(page.days)
    original = channels["self"]
    zeros = np.zeros(30)
    channels["self"] = original | dict(named=zeros, listed=zeros)
    return replace(page, days=channels)


def alternatives(notes, infos, reader, mode):
    p, track, worked = reader.infer(notes, infos, mode, True)

    def bit(key):
        return track[key][0]

    posterior = np.stack(
        [
            bit("social"),
            bit("D1"),
            bit("G2"),
            bit("exercise"),
            bit("G1"),
            bit("A1"),
            bit("Ctrl2"),
            bit("E1"),
            worked,
            bit("A2"),
            np.zeros_like(worked),
        ],
        1,
    )
    # Outside meals are part of the joint meal model. Its event is H < M.
    coef = infos.base.new_tensor(reader.meals["coef"])
    if mode == "offset":
        coef = torch.zeros_like(coef)
    weights = torch.softmax((infos.base + infos.features @ coef).flatten(2), 2).reshape_as(infos.base)
    posterior[:, -1] = (weights * infos.outside).sum((2, 3)).numpy().clip(0, 1)
    assert posterior.shape == (notes.size, len(cohort.DAILY), 30)
    return p, posterior


class Diary:
    def __init__(self, edition):
        self.source = edition
        self.names = rd.lexicon(daily.records(edition, "train"))
        self.rows = fit.pages(edition, "train")
        self.labels = data.public(edition, "train")[1]
        all_days = rd.Notes(self.rows)
        info = meal.factors(all_days)
        self.reader = full.prepare(all_days, info, self.labels)
        anon = fit.fit(rd.Notes(self.rows, "hidden"), self.labels, full.PENALTY, steps=full.ACTIVE)
        self.anonymous = replace(self.reader, params=anon)
        self.global_model = control.train(
            self.rows, all_days, self.labels, supplied=full.expanded(self.rows, all_days, info)
        )
        self.design = model.diary_sets(self.rows, model.PRIMARY)
        train, _ = daily.tables(self.design, self.design)
        self.trees = {k: forest.fit(train, self.labels, k == ET) for k in (RF, ET)}

    def identity(self):
        coeff = self.reader.meals["coef"]
        return hashof(
            dict(
                seed=self.source,
                names=sorted(self.names),
                params=self.reader.params["parameters"],
                missing=self.reader.missing,
                meals=coeff,
                anon=self.anonymous.params["parameters"],
            )
        )

    def predict(self, texts):
        pages = [rd.page(t, self.names) for t in texts]
        notes = rd.Notes(pages)
        info = meal.factors(notes)
        prior, latent = {}, {}
        for name, panel, reader, mode in (
            (LOCAL, notes, self.reader, "fitted"),
            (FIXED, notes, self.reader, "offset"),
            (ANON, rd.Notes(pages, "hidden"), self.anonymous, "fitted"),
            (NOVEL, rd.Notes([stripped(p) for p in pages]), self.reader, "fitted"),
        ):
            prior[name], latent[name] = alternatives(panel, info, reader, mode)
        prior[HARD] = self.reader.infer(notes, info, "daily-mode")
        u = self.global_model.estimate(pages, notes, None, supplied=full.expanded(pages, notes, info))
        np.testing.assert_allclose(u["offset"], prior[FIXED], atol=1.0e-10)
        prior[KERNEL], prior[TREES], prior[REG] = u["kernel"], u["trees"], u["residual"]
        prior[MIX] = (prior[LOCAL] + prior[TREES]) / 2
        prior[SAME] = model.from_diaries(self.rows, self.labels, pages, model.PRIMARY)[0]
        _, m = daily.tables(self.design, model.diary_sets(pages, model.PRIMARY))
        for key, tree in self.trees.items():
            prior[key] = forest.apply(tree, m)
        assert set(prior) == set(TEXT) and set(latent) == set(LATENT)
        return prior, latent


class Votes:
    def __init__(self, s):
        self.train = mk.training(s)
        self.ref = ref.restore(s)
        x, y = data.public(s, "calibration")
        prob = model.from_atoms(*self.train, x)
        self.threshold = model.calibrate(prob, y, x)

    def predict(self, ballots):
        x = data.encode(ballots)
        grid = model.from_atoms(*self.train, x)
        pred, keep, posterior = ref.answers(self.ref, ballots)
        return {GRID: calls(grid, model.accept(grid, self.threshold, x)), REF: calls(posterior, keep, pred)}


class Predictor:
    def __init__(self, s):
        self.base = Diary(s)
        self.votes = Votes(s)
        trial, _ = self.base.predict(daily.records(s, "calibration"))
        y = data.public(s, "calibration")[1]
        self.cut = {k: model.calibrate(p, y) for k, p in trial.items() if k != NOVEL}
        self.cut[NOVEL] = self.cut[LOCAL]
        self.meta = dict(fit=self.base.identity(), cuts=self.cut | {GRID: self.votes.threshold})

    def predict(self, rows):
        texts, ballots = zip(*rows, strict=True)
        out, life = self.base.predict(texts)
        claims = {k: calls(p, model.accept(p, self.cut[k])) for k, p in out.items()}
        claims.update(self.votes.predict(ballots))
        assert set(claims) == set(ARMS)
        return dict(systems=claims, day={k: pack(p.astype("<f4")) for k, p in life.items()}, training=self.meta)


@lru_cache(1)
def get(s):
    return Predictor(s)


def path(b):
    return ROOT / f"wave-{b}.json"


def retrieve(b, stamp):
    rec = load(path(b))
    assert rec["stamp"] == stamp and rec["batch"] == b and rec["edition"] == cohort.fit(b)
    n = cohort.N if b < 0 else cohort.OBS
    out = rec["result"]
    assert set(out["systems"]) == set(ARMS) and set(out["day"]) == set(LATENT)
    for y in out["systems"].values():
        arrays(y, n)
    for name in LATENT:
        z = read(out["day"][name], (n, len(cohort.DAILY), 30), "<f4")
        assert np.isfinite(z).all() and np.all(z >= 0) and np.all(z <= 1)
    return rec


def run(b, stamp):
    t = monotonic()
    if not path(b).is_file():
        rows, info = cohort.obtain(b)
        assert len(rows) == (cohort.N if b < 0 else cohort.OBS)
        s = cohort.fit(b)
        print("prompted", b, s, hashof(info)[:16], round(monotonic() - t, 2), flush=True)
        result = get(s).predict(rows)
        commit(path(b), dict(batch=b, edition=s, stamp=stamp, info=info, result=result))
    print("saved", b, hashof(retrieve(b, stamp))[:16], round(monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    from . import dated_lock as lock

    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--stride", type=int, required=True)
    opt = ap.parse_args()
    assert 0 <= opt.start < opt.stride <= cohort.BATCHES and opt.stride % 4 == 0
    stamp = lock.verify()
    if opt.start < 4:
        run(opt.start - 4, stamp)
    for i in range(opt.start, cohort.BATCHES, opt.stride):
        run(i, stamp)
