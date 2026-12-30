"""Test exactly which parts of the 96 and 128 update controls are identical.

Inspect low-rank updates on CPU without materializing any dense model.
"""

import argparse
import itertools
import math
from collections import defaultdict

import numpy as np
from safetensors import safe_open

from .assessment import TRIALS, identity
from .freeze import commit, hashof, load
from .learn import SAVE
from .sample import OUT

HERE = OUT / "horizon"
SIZES = (4, 8)
MODES = ("base", "recall")
STEPS = (32, 64, 96)


def magnitude(A, B):
    """Frobenius norm squared of B @ A, using small Gram matrices only."""
    assert A.shape[0] == B.shape[1]
    total = float(np.sum((A @ A.T) * (B.T @ B)))
    assert total >= -1.0e-10
    return max(0.0, total)


def measure(path_b, path_a):
    counts = defaultdict(int)
    totals = defaultdict(float)
    with safe_open(path_b, framework="numpy") as later, safe_open(path_a, framework="numpy") as early:
        assert later.keys() == early.keys()
        keys = later.keys()
        pairs = [k.partition(".lora_A.")[0] for k in keys if k.endswith(".lora_A.weight")]
        assert 2 * len(pairs) == len(later.keys())
        for prefix in pairs:
            k1, k2 = (prefix + f".lora_{j}.weight" for j in ("A", "B"))
            a, b, c, d = [
                handle.get_tensor(k).astype(np.float64) for handle in (early, later) for k in (k1, k2)
            ]
            assert a.shape == c.shape and b.shape == d.shape and a.shape[0] == b.shape[1] == 16
            if not (np.array_equal(a, c) and np.array_equal(b, d)):
                counts["different"] += 1
            # DC - BA = (D - B) C + B (C - A).
            # Forming the small differences first avoids cancellation for tiny updates.
            left = np.vstack((c, c - a))
            right = np.hstack((d - b, b))
            for k, v in (("old", magnitude(a, b)), ("new", magnitude(c, d)), ("diff", magnitude(left, right))):
                totals[k] += v
            counts["modules"] += 1
    return dict(**counts, **totals, relative=math.sqrt(totals["diff"] / totals["old"]))


def verify():
    rng = np.random.default_rng(531)
    for delta in (0.0, 1e-8, 0.3, 1.0):
        a, b = rng.normal(size=(7, 17)), rng.normal(size=(15, 7))
        c, d = a + delta * rng.normal(size=a.shape), b + delta * rng.normal(size=b.shape)
        v = magnitude(np.vstack((c, c - a)), np.hstack((d - b, b)))
        expected = np.sum((d @ c - b @ a) ** 2)
        assert abs(v - expected) <= 1.0e-20 + expected * 1.0e-7


def filename(b, mode, t):
    return HERE / f"{b}-{mode}-{t}.json"


def snapshot(name, j):
    return SAVE / name / f"checkpoint-{j}" / "adapter_model.safetensors"


def analyze(b, mode, t):
    path = filename(b, mode, t)
    tags = [f"{mode}-{b}-{method}-{t}" for method in ("uniform", "vanilla")]
    source, target = tags
    if not all((OUT / tag / "done.json").exists() for tag in tags):
        print("pending", source, flush=True)
        return False
    a, c = [load(OUT / tag / "spec.json") for tag in tags]
    x, y = [d["plan"]["schedule"] for d in (a, c)]
    assert len(x) == 96 * 32 and len(y) == 128 * 32 and x == y[: len(x)]
    info = {}
    for j in (*STEPS, 128):
        info[str(j)] = {tag: identity(snapshot(tag, j)) for tag in tags if j != 128 or tag == target}
    steps = []
    for j in range(96):
        left, right = (load(OUT / tag / f"draw-{j:03d}.json")["samples"] for tag in tags)
        assert len(left) == len(right) == 256
        for col in (left, right):
            assert [v[0] for v in col] == [i for i in x[j * 32 : j * 32 + 32] for _ in range(8)]
        steps.append(sum(u != v for u, v in zip(left, right, strict=True)))
    saved = [len(set(info[str(j)].values())) == 1 for j in STEPS]
    dif = measure(snapshot(target, 128), snapshot(target, 96))
    name = OUT / "trajectories" / (target + ".json")
    tdata = load(name)
    assert len(tdata["steps"]) == 128 and tdata["name"] == target
    tail = tdata["steps"][96:]
    stats = dict(
        program=identity(__file__),
        checkpoints=info,
        exact_model=saved,
        exact_prefix=sum(steps) == 0,
        sample_changes=steps,
        schedule=hashof(x),
        norms=dif,
        log=identity(name),
        gradients=sum(z["gradient"] > 0 for z in tail),
        mixed=sum(z["mixed"] for z in tail),
        correct=sum(z["hit"] for z in tail),
        agreement=sum(z["yes"] for z in tail),
    )
    commit(path, stats)
    print(
        source,
        stats["exact_prefix"],
        saved,
        stats["gradients"],
        stats["mixed"],
        round(100 * dif["relative"], 7),
        stats["agreement"],
        flush=True,
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    p.add_argument("--only-new", action="store_true")
    a = p.parse_args()
    verify()
    files = {}
    for b, m, t in itertools.product(SIZES, MODES, TRIALS):
        path = filename(b, m, t)
        if path.is_file() and a.only_new:
            assert load(path)["program"] == identity(__file__)
        else:
            analyze(b, m, t)
        if path.exists():
            files[path.name] = identity(path)
    if a.complete:
        assert len(files) == len(SIZES) * len(MODES) * len(TRIALS)
        commit(HERE / "complete.json", files)
