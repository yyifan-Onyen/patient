"""Independent reading sensitivity, fixed before any new reader output.

Every design remains in the all-source analysis. For the prespecified
sensitivity measures we report exact counts, the retained fraction in each
family, conditional rates, and bounds obtained by adversarially changing
the unverified outcomes below. Conditioning on reader agreement can make
the task easier. These contrasts cannot validate clinical disclosure.
"""

import argparse

import numpy as np

from . import memo_audit as audit
from . import prefix_score as score
from .assessment import identity
from .freeze import commit, hashof, load

px, met, rev = score.px, score.met, score.rev
LABELS = (met.PRIMARY, *score.policy.CONTRASTS)
FOCUS = ("all", "status", "status_target", "status_all", "authored", "authored_all")
OUT = score.ROOT / "sensitivity"
PATH = OUT / "protocol.json"


def protocol(write=False):
    info = dict(
        program=identity(__file__),
        scope=score.registration(),
        body=identity(audit.__file__),
        panel=rev.plan(),
        methods=list(LABELS),
        filters=list(FOCUS),
        endpoints=list(score.PAIRS),
        sentence="Both judges select the intended name under each name assignment on both surfaces.",
        mentions="Four target facts require agreement in each note under both word assignments. "
        "All facts adds eight role and irrelevant checks for 12 in total.",
        authored="Both bodies used writer drafts, plus both non-scripted statuses when applicable. "
        "Scripted decisions are retained verbatim and never counted as writer drafts.",
        bounds="If every omitted design contributed minus one or plus one to the paired difference, "
        "respectively. These are finite-population sensitivity bounds, not confidence limits.",
        denominator="Use every designed profile for total and zero-for-exclusion. "
        "Use observed retained count for conditional rates; mark undefined quantities missing.",
    )
    if write:
        assert not any((score.rd.ROOT / p).exists() or (rev.ROOT / p).exists() for p in px.m.N)
        commit(PATH, info)
    assert load(PATH) == info
    return hashof(info)


def statuses(part):
    obj = load(rev.ROOT / part / "review.json")
    assert obj["plan"] == rev.plan()
    passing = {}
    for j in rev.r.REVIEWERS:
        observed, refs = rev.grade(part, j)
        assert refs == obj["refs"][j]
        assert {s: v.tolist() for s, v in observed.items()} == obj["result"][j]
        passing[j] = {k: (v == 0).all(axis=1) for k, v in observed.items()}
    assert len(passing) == 2
    pair = {}
    for key in px.SURFACES:
        common = np.logical_and.reduce([v[key] for v in passing.values()])
        assert int(common.sum()) == obj["summary"][key]["both"]
        pair[key] = common
    return {key: pair[a] & pair[b] for key, (a, b) in score.PAIRS.items()}, hashof(obj)


def notes(part):
    info = {}
    votes = []
    for j in rev.r.REVIEWERS:
        entries, detail = audit.result(part, j)
        info[j] = detail
        a = entries["authored"]
        for other in met.ORDERED:
            assert np.array_equal(a["hit"][:, :12], entries[other]["hit"][:, :12])
        votes.append(a["hit"][:, :12])
    assert len(votes) == 2
    ok = np.logical_and.reduce(votes)
    return ok, hashof(info)


def filters(status, items, author):
    assert items.shape == (len(author), 12) and status.shape == author.shape
    assert status.dtype == items.dtype == author.dtype == bool
    allok = status & items.all(1)
    binding = status & items[:, audit.SLICES["binding"]].all(1)
    assert np.all(allok <= binding)
    kept = dict(
        all=np.ones_like(status),
        status=status,
        status_target=binding,
        status_all=allok,
        authored=author,
        authored_all=author & allok,
    )
    assert tuple(kept) == FOCUS
    return kept


def summarize(ok, success, families):
    n = len(ok)
    assert success.shape == (n, len(LABELS))
    assert np.isin(success, [0, 1]).all()
    total = int(ok.sum())
    missing = n - total
    result = {}
    for j, k in enumerate(LABELS):
        score_ = success[:, j]
        contrast = success[:, 0].astype(int) - score_
        won = int((contrast[ok] > 0).sum())
        lost = int((contrast[ok] < 0).sum())
        kept = int(score_[ok].sum())
        gap = won - lost
        interval = [(gap - missing) / n, (gap + missing) / n]
        assert interval[0] - 1.0e-12 <= float(contrast.mean()) <= interval[1] + 1.0e-12
        result[k] = dict(
            kept=kept,
            removed=int(score_[~ok].sum()),
            conditional=kept / total if total else None,
            zero=kept / n,
            wins=won,
            losses=lost,
            gain=gap / total if total else None,
            zero_gain=gap / n,
            range=interval if j else [0.0, 0.0],
        )
    counts = {q: int((ok & (families == q)).sum()) for q in px.m.FAMILIES}
    assert sum(counts.values()) == total
    return dict(size=n, approved=total, omitted=missing, digest=hashof(ok.tolist()), coverage=counts, methods=result)


def report(part):
    stamp = protocol()
    signals, inputs = score.load_all(part)
    families, subjects = met.split_source(part)
    authored = score.flags(part)
    status, witness = statuses(part)
    body, origin = notes(part)
    selected = [met.METHODS.index(s) for s in LABELS]
    reports = {}
    for key in score.PAIRS:
        cases = filters(status[key], body, authored[key])
        reports[key] = {}
        for b, values in signals.items():
            subset = values[key][:, selected]
            results = {k: summarize(v, subset, families) for k, v in cases.items()}
            reports[key][str(b)] = results
            print(
                part,
                b,
                key,
                *[
                    k + "=" + str(x["methods"][met.PRIMARY]["kept"]) + "/" + str(x["approved"])
                    for k, x in results.items()
                ],
                flush=True,
            )
    rec = dict(
        part=part,
        study=stamp,
        inputs=inputs,
        authored=hashof({k: a.tolist() for k, a in authored.items()}),
        statements=witness,
        notes=origin,
        population=hashof(subjects),
        results=reports,
    )
    commit(OUT / (part + ".json"), rec)
    print(hashof(rec))


def check():
    status = np.ones(8, dtype=bool)
    notes_ = np.ones((8, 12), dtype=bool)
    original = np.ones(8, dtype=bool)
    status[0] = False
    notes_[1, 3] = False
    notes_[2, 11] = False
    original[3] = False
    masks = filters(status, notes_, original)
    assert [v.sum() for v in masks.values()] == [8, 7, 6, 5, 7, 4]
    success = np.zeros((8, len(LABELS)), dtype=bool)
    families = np.array(list(px.m.FAMILIES) * 2)
    success[[0, 3, 5, 7], 0] = True
    success[[2, 6], 1] = True
    z = summarize(masks["authored_all"], success, families)
    assert z["approved"] == 4
    y = z["methods"][LABELS[1]]
    assert (y["wins"], y["losses"], y["gain"], y["range"]) == (2, 1, 0.25, [-0.375, 0.625])
    off = summarize(np.zeros(8, dtype=bool), success, families)
    assert off["methods"][LABELS[1]]["conditional"] is None
    assert off["methods"][LABELS[1]]["range"] == [-1.0, 1.0]
    for part in px.m.N:
        px.records(part)
        assert len(rev.inventory(part)[1]) == len(px.m.designs(part)) * 8
        print(part, len(px.m.designs(part)), int(score.flags(part)["prefix"].sum()))
    print("Paired masks and bounds verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "register", "verify", "report"))
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "report":
        for split in px.m.N:
            report(split)
    else:
        print(protocol(args.action == "register"))
