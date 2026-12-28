"""Secondary comparisons of changed status and unchanged detail readings."""

import argparse
from itertools import product

import numpy as np

from . import memo_tests as tests
from . import prefix_read as rd
from . import prefix_review as rev
from .assessment import identity
from .freeze import commit, hashof, load

px, met, policy = rd.px, rd.score, rd.policy
ROOT = px.ROOT / "scores"
PAIRS = {"prefix": px.SETS, "correction": px.DIFFICULT}
FAMILY = tuple(product(rd.study.SIZES, PAIRS, policy.CONTRASTS))


def registration(write=False):
    cfg = dict(
        study=rd.plan(),
        review=rev.plan(),
        code=identity(__file__),
        inference=identity(tests.__file__),
        family=[list(r) for r in FAMILY],
        method=met.PRIMARY,
        seed=22271,
        bootstrap=20000,
        decisions="All 16 responses correct under each pair. Four equal relation strata. "
        "Keep all designs, even if a note or a status uses a fallback. "
        "Count zero-for-fallback and conditional successes separately. "
        "For the correction scripts the authored flag refers only to the notes.",
        comparisons="Report all 40 paired differences with the registered method for the original "
        "family, as a separate exploratory family. Keep term-specific displays descriptive.",
        sensitivity="Consensus means both reviewers chose the intended name in both name assignments "
        "and under both surfaces. Separate sensitivity checks require exact agreement "
        "on the 12 note facts as well. No selection of the primary population.",
    )
    if write:
        assert not any((rd.ROOT / part).exists() or (rev.ROOT / part).exists() for part in px.m.N)
        commit(ROOT / "plan.json", cfg)
    assert load(ROOT / "plan.json") == cfg
    return hashof(cfg)


def flags(part):
    allrows = px.records(part)
    good = np.array([z["body_original"] for z in allrows])
    marks = {name: good & np.array([v["variants"][name]["pick"] >= 0 for v in allrows]) for name in px.SETS}
    marks.update({name: good for name in px.DIFFICULT})
    for n, (a, b) in PAIRS.items():
        marks[n] = marks[a] & marks[b]
    assert int(marks["prefix"].sum()) == px.accounting(allrows)["complete"]
    return marks


def score(part, b):
    tag = registration()
    tables = {s: rd.expand(part, b, s) for s in rd.study.STAGES}
    family, subjects = met.split_source(part)
    predictions = {s: rd.predict(s, part, tables) for s in px.SURFACES}
    report = {s: met.metrics(px.items(part, s), predictions[s]) for s in px.SURFACES}
    for k, (a, v) in PAIRS.items():
        report[k] = met.both(report[a], report[v])
        for x in ("factual", "reverse"):
            assert np.array_equal(report[k][x], report[a][x]) and np.array_equal(report[k][x], report[v][x])
    valid = flags(part)
    stats = met.structure(report, valid, family)
    success = {k: y["complete"].astype(int).tolist() for k, y in report.items()}
    comparison = {}
    for k, z in report.items():
        record = {}
        for method in rd.read.TRUST:
            base = z["complete"][:, met.METHODS.index(method + "/first_pair")]
            protect = z["complete"][:, met.METHODS.index(method + "/protected")]
            if k in PAIRS:
                # Any baseline success on both versions also succeeds on each.
                assert np.all(base <= protect)
            record[method] = [int(np.sum(protect > base)), int(np.sum(protect < base))]
        comparison[k] = record
        m = stats[k]["rates"][met.PRIMARY]
        print(part, b, k, stats[k]["writer"], m["n"], m["aligned"], m["double"], record["balanced"])
    doc = dict(
        part=part,
        size=b,
        plan=tag,
        summary=stats,
        success=success,
        columns=list(met.METHODS),
        valid={k: v.tolist() for k, v in valid.items()},
        certified=comparison,
        subjects=subjects,
        evidence={k: hashof(v[-1]) for k, v in tables.items()},
        predictions=hashof(predictions),
    )
    commit(ROOT / part / f"{b}.json", doc)
    print(hashof(doc), flush=True)


def load_all(part):
    data = {}
    signatures = {}
    names = met.split_source(part)[1]
    for b in rd.study.SIZES:
        file = ROOT / part / f"{b}.json"
        doc = load(file)
        assert doc["plan"] == registration() and doc["columns"] == list(met.METHODS)
        assert doc["subjects"] == names and doc["part"] == part and doc["size"] == b
        data[b] = {k: np.array(y, dtype=int) for k, y in doc["success"].items()}
        assert all(v.shape == (len(names), 85) and np.isin(v, [0, 1]).all() for v in data[b].values())
        signatures[str(b)] = identity(str(file))
    return data, signatures


def comparisons(part):
    data, inputs = load_all(part)
    matrix = np.stack(
        [
            data[b][k][:, met.METHODS.index(met.PRIMARY)] - data[b][k][:, met.METHODS.index(other)]
            for b, k, other in FAMILY
        ],
        axis=1,
    )
    tag = registration()
    cfg = load(ROOT / "plan.json")
    families, _ = met.split_source(part)
    details = tests.simulations(matrix, families, cfg["bootstrap"], cfg["seed"])
    for test, (b, endpoint, control) in zip(details["contrasts"], FAMILY, strict=True):
        test.update(size=b, endpoint=endpoint, control=control)
        if control in ("joint", "vote", "once/protected"):
            print(part, b, endpoint, control, test["wins"], test["losses"], test["interval"], test["adjusted"])
    payload = dict(plan=tag, source=inputs, part=part, result=details)
    commit(ROOT / part / "contrasts.json", payload)
    print(hashof(payload), flush=True)


def checks():
    assert len(FAMILY) == 40 and len(set(FAMILY)) == 40
    for part in px.m.N:
        expected = flags(part)
        assert expected["prefix"].sum() <= expected["correction"].sum()
        for k in px.SURFACES:
            pubs = px.inputs(part, k)
            assert len(pubs) == 4 * len(expected[k])
        print(part, {k: int(y.sum()) for k, y in expected.items()})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("job", choices=("check", "register", "score", "comparisons"))
    a.add_argument("--size", type=int, choices=rd.study.SIZES)
    args = a.parse_args()
    if args.job == "check":
        checks()
    elif args.job == "register":
        print(registration(True))
    else:
        for part in px.m.N:
            if args.job == "score":
                assert args.size
                score(part, args.size)
            else:
                comparisons(part)
