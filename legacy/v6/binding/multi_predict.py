"""After registration, make predictions without reading test targets."""

import argparse
from itertools import product
from time import monotonic

import numpy as np

from . import multi_daily as md
from . import multi_diary as parser
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_reference as ref
from . import multi_source as d
from .freeze import commit, hashof, load

# isort: off
from survey2agent.methods.llm_sources import FrozenBulkJSONSource, FrozenFewShotDirSource, StructLLMSource

# isort: on

OUT = d.RUN / "predictions"
LLMS = ("gpt-5.4", "gemini_p2", "qwen3-235b-a22b-2507", "deepseek-v3.2")
TYPES = ("direct", "schema-aware")
MODES = ("direct", "extracted")
FIXED = (*(f"{a}-{b}" for a, b in product(LLMS, TYPES)), "struct-oracle", "struct-extracted")
COMPONENTS = ("nominal", "linear", "ordered")
FEW = "gpt-5.4-few-shot"


def variants(s):
    return [
        model.PRIMARY,
        model.MARGINAL,
        *COMPONENTS,
        *model.random_maps(),
        *(f"{a}-{b}" for a, b in product((model.ATOMS, "DSNBF"), MODES)),
        *FIXED,
        *([FEW] if s == d.SEEDS[0] else []),
    ]


def pack(pick, keep, extra):
    shape = (d.SPLITS["test"], d.NQ)
    assert pick.shape == keep.shape == shape and keep.dtype == bool and pick.dtype.kind == "i"
    assert np.all((pick >= -1) & (pick < np.asarray(d.WIDTHS)))
    return dict(pred=pick.tolist(), keep=keep.tolist(), extra=extra)


def threshold(p, target, atoms=None):
    n = len(target)
    cut = model.calibrate(p[:n], target, atoms[:n] if atoms is not None else None)
    gate = model.accept(p[n:], cut, atoms[n:] if atoms is not None else None)
    return pack(p[n:].argmax(2), gate, dict(cut=cut, prob=p[n:].tolist(), calibration=hashof(p[:n].tolist())))


def diarist(s, store, needed):
    a = d.resources()
    train = md.cards(s, "train")
    cal = md.cards(s, "calibration")
    _, targets = d.public(s, "train")
    _, ct = d.public(s, "calibration")
    memory = [md.visible(a, s, uid) for uid in a.ids["test"]]
    test = [parser.parse(z) for z in memory]
    for before, text in zip(test, memory, strict=True):
        parser.check(before, parser.parse(parser.scrub(text, reverse=True)))
    for kind in [model.PRIMARY, model.MARGINAL, *model.random_maps()]:
        if not needed(kind) and (kind != model.PRIMARY or not any(needed(c) for c in COMPONENTS)):
            continue
        p, other = model.from_diaries(train, targets, cal + test, kind)
        store(kind, threshold(p, ct))
        if kind == model.PRIMARY:
            assert set(other) == set(COMPONENTS)
            for k, r in other.items():
                store(k, threshold(r, ct))


def resolver(s, store):
    a = d.resources()
    x, y, z = mk.training(s)
    v, ct = d.public(s, "calibration")
    for route in MODES:
        nodes = [a.atom(s, uid, route) for uid in a.ids["test"]]
        grid = np.concatenate([v, d.encode(nodes)])
        p = model.from_atoms(x, y, z, grid)
        store(f"{model.ATOMS}-{route}", threshold(p, ct, grid))
        q, keep, dist = ref.answers(ref.restore(s), nodes)
        store(f"DSNBF-{route}", pack(q, keep, dict(prob=dist.tolist())))


def cached(a):
    # Recreate the exact upstream directory names from the checksum-verified archive.
    folder = d.BASE / "frozen" / d.DATA
    root = folder / "method_outputs"
    for name, source in a.paths.items():
        if name.startswith("method_outputs/") and name.endswith(".json"):
            path = folder / name
            assert path.resolve().is_relative_to(root)
            blob = a.zip.read(source)
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with path.open("xb") as f:
                        f.write(blob)
                except FileExistsError:
                    pass
            assert path.read_bytes() == blob
    assert root.is_dir() and (root / "frozen_artifact_quirks.json").is_file()
    return root


def baselines(s, store):
    a = d.resources()
    root = cached(a)
    sources = {f"{name}-{mode}": FrozenBulkJSONSource(name, s, mode, root=root) for name, mode in product(LLMS, TYPES)}
    for mode in ("oracle", "extracted"):
        sources[f"struct-{mode}"] = StructLLMSource(mode, s, root=root)
    if s == d.SEEDS[0]:
        sources[FEW] = FrozenFewShotDirSource("gpt-5.4", s, root=root)
    for arm, provider in sources.items():
        data = [[provider.get(uid, q) for q in d.QUESTIONS] for uid in a.ids["test"]]
        y = np.array(
            [
                [d.SPACES[j].index(z.answer) if z.answer in d.SPACES[j] else -1 for j, z in enumerate(line)]
                for line in data
            ]
        )
        keep = np.array([[not z.would_skip for z in line] for line in data])
        store(arm, pack(y, keep, dict(invalid=int((y < 0).sum()))))


def dest(s, method):
    assert s in d.SEEDS and method in variants(s)
    return OUT / s / f"{method}.json"


def evaluate(s, phase):
    from .multi_plan import verify

    stamp = verify()
    tic = monotonic()

    def missing(method):
        return not dest(s, method).is_file()

    def publish(method, doc):
        path = dest(s, method)
        value = dict(method=method, seed=s, stamp=stamp, answers=doc)
        commit(path, value)
        print(s, method, hashof(value)[:16], round(monotonic() - tic, 1), flush=True)

    if phase == "diary":
        diarist(s, publish, missing)
    elif phase == "grid":
        resolver(s, publish)
    elif phase == "reference":
        baselines(s, publish)
    elif phase == "check":
        versions = {}
        for arm in variants(s):
            row = load(dest(s, arm))
            assert row["method"] == arm and row["seed"] == s and row["stamp"] == stamp
            versions[arm] = hashof(row)
        commit(OUT / s / "receipt.json", versions)
        print(s, len(versions), hashof(versions))
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("phase", choices=("diary", "grid", "reference", "check"))
    a.add_argument("seeds", nargs="+", choices=d.SEEDS)
    args = a.parse_args()
    for s in args.seeds:
        evaluate(s, args.phase)
