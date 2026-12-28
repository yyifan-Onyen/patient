"""Recount every person from schedule integers and sealed decisions.

No fitted probability, graph constructor, class lookup or score calculation
from the original implementation is used in the recount. We share only the
generator, parser, frozen input protocol and final results for comparison.
"""

import zlib
from argparse import ArgumentParser
from base64 import b64decode, b64encode
from functools import lru_cache
from itertools import combinations

import numpy as np

from . import plan_counts as fit
from . import plan_input as env
from . import plan_registry as reg
from . import plan_score as initial
from .assessment import identity
from .freeze import commit, hashof, load

HERE = fit.HERE / "recount"
SHAPE = (2, 2, 14, 2, 3, 2)
WORDS = np.arange(16384)
FLAGS = (WORDS[:, None] >> np.arange(14)) % 2
DIST = np.array([i.bit_count() for i in range(16384)])


def number(bits):
    return sum((1 << j) for j, b in enumerate(bits[16:]) if b)


@lru_cache(maxsize=460)
def schedules(tag, margins):
    group = np.array(tag)[:, None] == np.arange(4)
    ok = (FLAGS @ group.astype(int) == margins).all(1)
    seq = WORDS[ok].tolist()
    pairs = [(x, y) for x, y in combinations(range(len(seq)), 2) if (seq[x] ^ seq[y]).bit_count() == 2]
    i, j = np.array(pairs, dtype=int).reshape(-1, 2).T
    assert 1 <= len(seq) <= 400
    assert len(set(np.bincount(np.r_[i, j], minlength=len(seq)))) == 1
    return {a: k for k, a in enumerate(seq)}, i, j


def truth(first, second, occurred, answers):
    tags = tuple((2 * (i >= 7)) + int(is_weekend) for i, is_weekend in enumerate(first.summary.weekend[16:]))
    counts = tuple(sum(int(y) for x, y in zip(tags, first.planned[16:], strict=True) if x == k) for k in range(4))
    idx, u, v = schedules(tags, counts)
    x, y = idx[number(first.planned)], idx[number(second.planned)]
    assert first.summary == second.summary and first.planned[:16] == second.planned[:16]
    assert (x == y) == (len(u) == 0)
    if x != y:
        assert ((u == min(x, y)) & (v == max(x, y))).sum() == 1
    n = sum(counts)
    outside = sum(a and not b for a, b in zip(occurred[:16], first.planned[:16], strict=True))
    events = number(occurred)
    c = DIST[events & np.array(list(idx))]
    frac = c / max(1, n)
    followed = np.searchsorted([0.25], frac, side="right") + (frac > 0.5)
    missed = np.digitize(outside + events.bit_count() - c, [4, 7])
    if n == 0:
        followed.fill(3)
    if not any(occurred):
        missed.fill(3)
    result = np.column_stack((followed, missed))
    np.testing.assert_array_equal(result[[x, y]], answers)
    return result, u, v, x, y


def tally(story, predictions, state):
    occurred, second, answers = state
    a, b = [fit.observe(t, "reports") for t in (story, second)]
    gold, u, v, x, y = truth(a, b, occurred, answers)
    n = len(gold)
    assert (n, len(u), x) == tuple(predictions[k] for k in ("n", "edges", "original"))
    arr = b64decode(predictions["table"], validate=True)
    values = np.frombuffer(zlib.decompress(arr), np.uint8).reshape(28, n, 2)
    assert np.all(values < 4)
    tallies = np.zeros((2, 28, 2, 3, 2), dtype=int)
    for q in range(2):
        hits = values[:, :, q] == gold[:, q]
        tallies[0, :, q, 0, 0] = hits.sum(1)
        tallies[1, :, q, 0, 0] = hits[:, x]
        tallies[0, :, q, 0, 1] = n
        tallies[1, :, q, 0, 1] = 1
        if len(u) > 0:
            # Recount how many edges inside each class have both ends right.
            changed = gold[u, q] != gold[v, q]
            for t, mask in enumerate([~changed, changed], 1):
                failures = (~hits[:, u[mask]] | ~hits[:, v[mask]]).sum(1)
                tallies[0, :, q, t, 0] = mask.sum() - failures
                tallies[0, :, q, t, 1] = mask.sum()
            j = 1 + int(gold[x, q] != gold[y, q])
            tallies[1, :, q, j, 0] = hits[:, x] & hits[:, y]
            tallies[1, :, q, j, 1] = 1
    assert 0 <= tallies.min() <= tallies.max() < 65535
    return tallies.reshape(SHAPE).astype("<u2")


def normalize(a):
    t = np.array(a, dtype=float)
    t[..., 0, :] /= t[..., 0, 1, None]
    edges = np.maximum(1, t[..., 1:, 1].sum(-1))
    t[..., 1:, :] /= edges[..., None, None]
    return t


def recount(b):
    src = env.record(b, reg.verify())
    proof = reg.sealed()
    path = HERE / f"{b:03d}.json"
    if not path.exists():
        checks, text, reference = env.generate(b, score=True)
        assert checks == src["facts"]
        total = np.stack([tally(t, r, s) for t, r, s in zip(text, src["series"], reference, strict=True)])
        old = load(initial.ROOT / f"{b:03d}.json")
        np.testing.assert_allclose(normalize(total).sum(0), old["stats"], atol=1e-12, rtol=0)
        obj = dict(
            seal=proof,
            b=b,
            prior=hashof(src),
            code=identity(__file__),
            counts=b64encode(zlib.compress(total.tobytes())).decode("ascii"),
        )
        commit(path, obj)
    z, _ = read(b, proof)
    assert z["prior"] == hashof(src)
    print("Verified", b, hashof(z), flush=True)


def read(b, proof):
    obj = load(HERE / f"{b:03d}.json")
    assert obj["seal"] == proof and obj["b"] == b and obj["code"] == identity(__file__)
    return obj, np.frombuffer(zlib.decompress(b64decode(obj["counts"])), dtype="<u2").reshape(env.N, *SHAPE)


def ratios(s):
    win, total = s[..., 0], s[..., 1]
    assert (total > 0).all()
    ratio = win / total
    w = np.array([[0, 1, 1], [0, 1, 6]], float).T
    coupled = (win @ w) / (total @ w)
    avg = ratio[..., 1:].mean(-1, keepdims=True)
    return np.concatenate([ratio, coupled, avg], axis=-1) * 100


def combine():
    proof = reg.sealed()
    result = load(initial.RESULT)
    assert result["seal"] == proof
    assert hashof(result) == "c30dab01e5c67ee6ded16363e0292f86a67e39024e0e7b07303e921865198f9f"
    keys = []
    batches = []
    sizes = []
    for b in range(env.BATCHES):
        z, raw = read(b, proof)
        keys.append(hashof(z))
        sizes.append(raw[:, 0, 0, 0, 0, :, 1])
        batches.append(normalize(raw).sum(0))
    s = np.stack(batches)
    a = np.concatenate(sizes).astype(int)
    nodes = a[:, 0].sum()
    edges = a[:, 1:].sum(1)
    counts = [len(edges), int((edges > 0).sum()), int(nodes), int(edges.sum())]
    assert counts == [result[k] for k in ("n", "valid", "nodes", "edges")]
    for t, r in [(s.sum(0), result["individual"]), (s.sum((0, 4)) / 2, result["values"])]:
        np.testing.assert_allclose(ratios(t), r, rtol=0, atol=1e-10)
    byfit = np.stack([ratios(s[i::4].sum((0, 4)) / 2) for i in range(4)])
    joint = byfit[:, :, :, 8] - byfit[:, :, :, 4]
    cap = byfit[:, :, :, 10] - byfit[:, :, :, 4]
    print("Uniform W by fit", joint[:, 0, :, 4].round(2).tolist(), cap[:, 0, :, 4].round(2).tolist())
    print("Sampled W by fit", joint[:, 1, :, 4].round(2).tolist(), cap[:, 1, :, 4].round(2).tolist())
    obj = dict(code=identity(__file__), based=hashof(result), records=keys, counts=counts, conditional=byfit.tolist())
    commit(HERE / "summary.json", obj)
    print(counts, hashof(obj))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("batch", "report"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    arg = p.parse_args()
    if arg.action == "report":
        combine()
    else:
        assert 0 <= arg.start < arg.stride
        for batch in range(arg.start, env.BATCHES, arg.stride):
            recount(batch)
