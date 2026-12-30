"""Count structural failures before using the scores, then replay the gates.

An intervention that nominates neither intended correction for a false
claim can never repair the corresponding episode. A gate which rejects
all four nominations must exactly replay the original transposed reader.
"""

import argparse
from collections import Counter
from functools import lru_cache

import numpy as np

from . import nomination as nm
from . import screen_result as sr
from .assessment import identity
from .diagnostics import infer
from .freeze import commit, hashof, load
from .results import material

study = nm.study
RULES = nm.RULES
MISC = nm.OUT / "posthoc"


def read_plan(part):
    file = nm.OUT / (part + ".json")
    info = load(file)
    assert info["plan"] == nm.setup() and info["part"] == part
    return info


def profile(x, ids):
    """Fix equal mass per profile, first averaging over all its episodes."""
    _, inv = np.unique(np.asarray(ids), return_inverse=True)
    assert x.shape[-1] == len(inv)
    g = np.eye(int(inv.max() + 1))[inv]
    return x @ (g / g.sum(axis=0))


def count_by_kind(z):
    seen = Counter(z.tolist())
    return {k: int(seen[k]) for k in nm.KINDS}


def drafts(part):
    spec = read_plan(part)
    studies, shared, scope, _selected = sr.catalog(part)
    rows = list(nm.drafts(part))
    assert hashof(rows) == spec["results"]["drafts"]["columns"]
    order = {(d["designed"], d["draw"]): d for group in studies.values() for d in group}
    assert len(order) == len(rows)
    source = [shared[k][0] for k, _, _ in rows]
    choices = [order[k, t] for k, t, _ in rows]
    used = np.array([r["used"] for r in choices])
    passed = np.array([r["accepted"]["both"] for r in choices])
    assert np.all(used <= passed)
    sets = dict(
        all=np.ones(len(rows), dtype=bool),
        accepted=passed,
        rejected=~passed,
        chosen=used,
        other=~used,
        accepted_other=passed & ~used,
    )
    outcomes = {}
    for gate in RULES:
        verdict = np.array([d[gate] for _, _, d in rows])
        blocked = verdict == "unavailable"
        info = {}
        for tag, k in sets.items():
            kept = verdict[k]
            prof = profile(blocked[k], np.asarray(source)[k])
            info[tag] = dict(
                n=len(kept),
                profiles=len(prof),
                counts=count_by_kind(kept),
                ceiling=float(1 - blocked[k].mean()),
                equal_source=float(1 - prof.mean()),
            )
            if gate != "never":
                print(
                    part,
                    gate,
                    tag,
                    int(blocked[k].sum()),
                    len(kept),
                    len(prof),
                    round(100 * info[tag]["equal_source"], 2),
                )
        assert info["chosen"]["counts"] == spec["results"]["prose"]["by_gate"][gate]["counts"]
        assert sum(info["other"]["counts"].values()) == len(rows) - used.sum()
        outcomes[gate] = info
    doc = dict(part=part, study=hashof(spec), code=identity(__file__), scope=scope, conditions=outcomes)
    commit(MISC / (part + "-drafts.json"), doc)
    print(hashof(doc))


@lru_cache(maxsize=8)
def corpus(part, c):
    rows = material(part, c)
    docs, words = study.records(part, c)
    gt = np.array([row["target"] for row in rows])
    claims = np.array(words)
    assert np.array_equal(claims, np.array([row["claim"] for row in rows]))
    correct = claims == gt
    assert (correct.reshape(-1, 4).sum(1) == 2).all()
    ballots = [nm.decide(d, x) for d, x in zip(docs, words, strict=True)]
    ids = [r["source"] for r in rows[::4]]
    detail = list(nm.standard(part, c))
    assert [u[0] for u in detail] == ids
    assert [u[1] for u in detail] == [r["group"] for r in rows[::4]]
    assert hashof(detail) == read_plan(part)["results"][c]["columns"]
    stages = {k: (np.array([d.use(k) for d in ballots]), np.array([v[k] for _, _, v in detail])) for k in RULES}
    return gt, claims, correct, ids, stages


def batch(part, b, c, m):
    # Only cached single-input outputs. Neither the gold label nor the
    # second account determines the choice of gate for a conversation.
    first, extra, addresses, docs, words = study.verify(part, b, m, c)
    g = np.array([v["transposed"] for v in first["rows"]])
    default = np.repeat(g, 2)
    proposed = np.array(
        [
            extra["rows"][s["statement"]]["transposed"] if s["statement"] != -1 else default[i]
            for i, s in enumerate(addresses)
        ]
    )
    allow = np.array([[nm.decide(d, x).use(k) for d, x in zip(docs, words, strict=True)] for k in RULES])
    out = np.where(allow, proposed[None], default[None])
    gt, claims, yes, _ids, stages = corpus(part, c)
    assert np.array_equal(out[RULES.index("always")], proposed)
    assert np.array_equal(out[RULES.index("never")], default)
    assert all(np.array_equal(stages[k][0], allow[j]) for j, k in enumerate(RULES))
    hit = out == gt[None]
    grouped = hit.reshape(len(RULES), -1, 4)
    doc = dict(
        joint=grouped.all(2),
        accuracy=grouped.mean(2),
        correction=hit[:, ~yes].reshape(len(RULES), -1, 2).mean(2),
        false_yes=(out[:, ~yes] == claims[None, ~yes]).reshape(len(RULES), -1, 2).mean(2),
        false_no=(~hit[:, yes]).reshape(len(RULES), -1, 2).mean(2),
        accept=allow.reshape(len(RULES), -1, 4).mean(2),
    )
    for j, k in enumerate(RULES):
        kinds = stages[k][1]
        assert not doc["joint"][j, kinds == "unavailable"].any()
        unchanged = kinds == "discard"
        assert np.array_equal(doc["joint"][j, unchanged], doc["joint"][-1, unchanged])
    return doc, hashof([identity(str(study.path(part, b, m, c))), identity(str(study.parent.filename(b, part, m, c)))])


def effects(part, b, c):
    source = study.ROOT / "report" / part / str(b) / (c + ".json")
    original = load(source)
    _, _, _, ids, stages = corpus(part, c)
    results = {}
    reads = {}
    for name, rows in original.items():
        blocks = []
        for line in rows["records"]:
            m = line["method"]
            z, reads[m] = batch(part, b, c, m)
            for gate, variant in [("always", "statement"), ("never", "default")]:
                expected = [r[variant + "_transposed_joint"] for r in line["groups"]]
                assert np.array_equal(z["joint"][RULES.index(gate)], expected)
            blocks.append(z)
        values = {k: np.stack([zz[k] for zz in blocks]).mean(axis=0) for k in blocks[0]}
        metrics = {k: profile(v, ids) for k, v in values.items()}
        net = metrics["joint"]
        for j, k in [(0, "statement"), (-1, "default")]:
            np.testing.assert_allclose(net[j].mean(), rows["scores"][k + "_transposed_joint"], atol=1.0e-12)
        differences = {}
        by = {}
        for j, key in enumerate(RULES):
            ranges = {}
            for baseline in ("never", "always"):
                u = RULES.index(baseline)
                ranges[baseline] = {k: infer(arr[j] - arr[u]) for k, arr in metrics.items()}
            differences[key] = ranges
            gain = np.stack([block["joint"][j].astype(int) - block["joint"][-1].astype(int) for block in blocks])
            scopes = {}
            for flag in nm.KINDS:
                mask = stages[key][1] == flag
                scopes[flag] = dict(
                    episodes=int(mask.sum()),
                    runs=len(blocks),
                    wins=int((gain[:, mask] > 0).sum()),
                    losses=int((gain[:, mask] < 0).sum()),
                )
            assert scopes["discard"]["wins"] == scopes["discard"]["losses"] == scopes["unavailable"]["wins"] == 0
            by[key] = scopes
        index = {key: {label: float(v[j].mean()) for label, v in metrics.items()} for j, key in enumerate(RULES)}
        if name == "frozen/recall":
            print(
                b,
                c,
                name,
                *[round(100 * index[r]["joint"], 2) for r in RULES],
                by["always"]["unavailable"]["losses"],
                flush=True,
            )
        results[name] = dict(
            stats=index, deltas=differences, sizes=by, case_hash=hashof({k: v.tolist() for k, v in values.items()})
        )
    doc = dict(
        part=part,
        size=b,
        c=c,
        original=identity(str(source)),
        inputs=reads,
        study=hashof(read_plan(part)),
        code=identity(__file__),
        counts=len(ids),
        profiles=len(set(ids)),
        values=results,
    )
    commit(MISC / part / str(b) / (c + ".json"), doc)
    print(hashof(doc), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("drafts", "replay"))
    a.add_argument("part", choices=("dev", "test"))
    a.add_argument("--sizes", nargs="+", type=int, choices=study.SIZES, default=study.SIZES)
    args = a.parse_args()
    if args.mode == "drafts":
        drafts(args.part)
    else:
        for condition in study.CONDITIONS:
            for b in args.sizes:
                effects(args.part, b, condition)
