"""Run release checks on training, calibration and development inputs."""

import argparse
import time

import numpy as np

from . import multi_daily as md
from . import multi_diary as parser
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_reference as ref
from . import multi_source as d


def validate(s, extended):
    start = time.monotonic()
    train = md.cards(s, "train")
    test = md.cards(s, "dev")
    cal = md.cards(s, "calibration")
    rows = train + cal + test
    docs = [p for part in ("train", "calibration", "dev") for p in md.records(s, part)]
    for record, text in zip(rows, docs, strict=True):
        parser.check(record, parser.parse(parser.scrub(text, reverse=True)))
    x, y, z = mk.training(s)
    u, truth = d.public(s, "dev")
    v, target = d.public(s, "calibration")
    outputs = {}
    a = model.from_atoms(x, y, z, np.concatenate([v, u]))
    outputs[model.ATOMS] = a, None
    same = model.from_atoms(x, y, z, u[::-1])
    np.testing.assert_allclose(a[-len(u) :], same[::-1], rtol=1.0e-6, atol=1.0e-7)
    for name in [model.PRIMARY, model.MARGINAL, *model.random_maps()[:1]]:
        p, parts = model.from_diaries(train, y, cal + test, name)
        outputs[name] = p, parts
        reverse, _ = model.from_diaries(train, y, test[::-1], name)
        np.testing.assert_allclose(p[-len(test) :], reverse[::-1], rtol=1.0e-6, atol=1.0e-7)
        singleton, _ = model.from_diaries(train, y, test[:1], name)
        np.testing.assert_allclose(reverse[-1:], singleton, rtol=1.0e-6, atol=1.0e-7)
    for name, (all_p, _) in outputs.items():
        t = all_p[: len(cal)]
        cut = model.calibrate(t, target, v if name == model.ATOMS else None)
        p = all_p[-len(test) :]
        keep = model.accept(p, cut, u if name == model.ATOMS else None)
        score = ref.results(p.argmax(-1), keep, truth)
        print(s, name, cut, " ".join(f"{k}={v:.5f}" for k, v in score.items()), flush=True)
    if extended:
        for j, name in enumerate(model.random_maps()):
            model.diary_sets(rows, name)
            if j % 8 == 7:
                print(s, "verified", j + 1, len(rows), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("seed", choices=d.SEEDS)
    a.add_argument("--extended", action="store_true")
    args = a.parse_args()
    validate(args.seed, args.extended)
