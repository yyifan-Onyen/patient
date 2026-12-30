"""Look ahead only where an earlier edit could justify the old answer.

Every request uses a public input, the old and proposed words at that
input, and replies to earlier witness checks. There is no label lookup.
The resulting predictions are used only after registering this follow-up.
"""

import argparse
import itertools
from collections import Counter
from dataclasses import asdict

from . import cap_priority as gate
from . import nested as n
from .assessment import identity
from .freeze import commit, hashof, load
from .involution import TOKEN, Reader, combine, read
from .transpose import BATCH, VIEW

HERE = n.ROOT / "lookahead"
w = n.w
LEVELS = ("word", "pair", "proposed")


def definition():
    a = load(n.ROOT / "comparison.json")
    d = load(n.ROOT / "priority.json")
    assert a["code"] == identity(n.__file__) and a["scope"] == hashof(w.fingerprint())
    assert d["source"] == hashof(a) and d["code"] == identity(gate.__file__)
    return dict(
        prior=hashof(d),
        sizes=list(w.SIZES),
        arms=list(w.PARTITIONS),
        conditions=list(w.CONDITIONS),
        view=VIEW,
        batch=BATCH,
        levels=list(LEVELS),
        design="Exploratory test-driven hypothesis. Compare every integer cap up to 64 "
        "using the same priority as before. The budget counts counterpart accounts. "
        "Report actual additional reading and token costs separately. "
        "The middle level uses only the initial query about each counterpart, "
        "the last also uses an edit to that counterpart.",
        code={
            x: identity(f"binding/{x}.py")
            for x in (
                "priority_probe",
                "cap_priority",
                "nested",
                "witness",
                "witness_report",
                "involution",
                "transpose",
            )
        },
    )


def check(save=False):
    d = definition()
    file = HERE / "plan.json"
    if save and not file.exists():
        assert not list(HERE.glob("*/*.json"))
        commit(file, d)
    assert load(file) == d
    return hashof(d)


def threatens(h, original, replies):
    if original["plain"] == original["transposed"] or any(a == z for a, z in replies.items()):
        return []
    counts = Counter(x.lower() for x in TOKEN.findall(h.history))
    classes = Counter(counts[x] for x in h.candidates())
    a = original["plain"]
    cost = classes[counts[a]] - 1
    assert len(replies) == cost
    answer = []
    for b, c in replies.items():
        if classes[counts[c]] - 1 < cost:
            x = h.swap(a, b)
            assert x.swap(a, b) == h and set(x.candidates()) == set(h.candidates())
            answer.append((b, c, x))
    return answer


def assemble(b, arm, stamp):
    name = w.label(b, arm)
    prior = load(w.HERE / "receipt.json")
    assert prior["scope"] == hashof(w.fingerprint())
    req = []
    records = {}
    for c in w.CONDITIONS:
        source = w.filename(b, "test", name, c)
        path = w.destination("test", b, arm, c)
        assert prior["files"][f"{b}-{arm}-{c}"] == {str(f): identity(str(f)) for f in (source, path)}
        baseline = load(source)["rows"]
        docs = w.inputs("test", c)[1]
        edges = load(path)["edges"]
        records[c] = list(zip(docs, baseline, edges, strict=True))
        for j, (h, r, tests) in enumerate(records[c]):
            for alt, old, q in threatens(h, r, tests):
                req.append((c, j, alt, old, q))
    weights = w.eligible(b, "test", [name])
    meta = dict(
        plan=stamp,
        name=name,
        weights=weights,
        requests=hashof([[c, j, u, v, asdict(q)] for c, j, u, v, q in req]),
        n=len(req),
    )
    return req, meta, records


def output(b, arm):
    return HERE / str(b) / (arm + ".json")


def verify(record, req, meta):
    assert meta == record["meta"] and len(req) == len(record["answers"])
    for (_c, _j, _alt, old, x), p in zip(req, record["answers"], strict=True):
        assert old == p["plain"] and set(p["words"]) <= set(x.candidates())
        assert p == combine(p["words"], p["observed"], p["intervention"])


def run(b, stamp):
    engine = None
    for arm in w.PARTITIONS:
        req, meta, _ = assemble(b, arm, stamp)
        path = output(b, arm)
        if path.exists():
            verify(load(path), req, meta)
            continue
        if engine is None:
            engine = Reader(b, batch=BATCH)
        if arm != "frozen":
            engine.set_weights(meta["name"])
        docs = [q for _, _, _, _, q in req]
        result = read(engine, docs, VIEW)
        print("read fields", list(result), flush=True)
        rec = dict(
            meta=meta,
            location=engine.placement,
            answers=result["rows"],
            first=result["actual"],
            second=result["alternate"],
        )
        verify(rec, req, meta)
        commit(path, rec)
        print("finished", b, arm, len(req), hashof(rec), rec["first"], rec["second"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("register", "check", "collect"))
    p.add_argument("b", type=int, nargs="?", choices=w.SIZES)
    a = p.parse_args()
    if a.mode == "collect":
        assert a.b in w.SIZES
        run(a.b, check())
    else:
        sig = hashof(definition())
        for size, arm in itertools.product(w.SIZES, w.PARTITIONS):
            req, tag, rows = assemble(size, arm, sig)
            print("lookahead", size, arm, len(req), tag["requests"], flush=True)
        assert check(a.mode == "register") == sig
        print(sig, flush=True)
