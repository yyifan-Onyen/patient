"""A separate out-of-domain evaluation on a public human-written task.

Closed binary choice uses a public answer menu, alphabetized within each
sentence. Word recovery does not. The two scores cannot be interchanged.
"""

import argparse
import math
import time

from . import freeze, involution, story, transpose, witness
from .assessment import identity
from .sample import OUT

DEST = OUT / "stories"
CLOSED = ("first", "orders", "exchange", "both")
OPEN = ("plain", "transposed", "checked")


def procedure():
    examples = story.corpus()
    files = ("story", "story_eval", "involution", "witness", "transpose", "task")
    return dict(
        programs={n: identity(f"binding/{n}.py") for n in files},
        primary=freeze.hashof(transpose.plan()),
        source=story.URL,
        blob=story.BLOB,
        content=story.FINGERPRINT,
        ids={str(e.index): e.status for e in examples},
        arms={str(b): transpose.methods(b) for b in (4, 8)},
        closed=list(CLOSED),
        closed_arm="frozen only",
        open=list(OPEN),
        primary_open="difference in both-correct count between checked and first guesses on 106 exact exchanges",
        primary_closed="difference between two orders of answers and a local lexical exchange on 131 published pairs",
        claims="descriptive transfer only, lowercase, no multiple testing, no competence or novelty rank claim",
    )


def register():
    design = procedure()
    freeze.commit(DEST / "registration.json", design)
    print("Stories", freeze.hashof(design), flush=True)
    return design


def decisions(q, scores):
    def diff(item, rev):
        x, y = scores[item.binary(rev)]
        return (1 - 2 * rev) * (x - y)

    a, b = diff(q, False), diff(q, True)
    other = q.exchange()
    u, v = (diff(other, False), diff(other, True)) if other else (-a, -b)

    def choose(x, tie):
        return int((x if x else tie) < 0)

    # A lexical change is generated privately for this one record. Equal
    # margins favor the hypothesis true of the first mentioned candidate.
    if other:
        x, y = [t.split()[-1] for t in q.options]
        order = q.account.candidates()
        tie = 1 if order.index(x) < order.index(y) else -1
    else:
        tie = a
    return dict(
        first=choose(a, 1),
        orders=choose(a + b, a),
        exchange=choose(a - u, tie),
        both=choose(math.fsum((a, b, -u, -v)), tie),
        proposed=int(other is not None),
        margins=[a, b, u, v],
    )


def closed(engine, independent):
    keys = sorted(
        {
            z.binary(rev)
            for item in independent
            for z in (item, item.exchange())
            if z is not None
            for rev in (False, True)
        }
    )
    tok = engine.tok

    def templated(q):
        rendered = tok.apply_chat_template(
            [dict(role="user", content=q)], add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        return tok.encode(rendered, add_special_tokens=False)

    answers = [tok.encode(a, add_special_tokens=False) for a in "AB"]
    assert [len(z) for z in answers] == [1, 1]
    output = [z[0] for z in answers]
    engine.cost.clear()
    t = time.monotonic()
    scores = engine.logps(list(map(templated, keys)), [output] * len(keys))
    logs = dict(zip(keys, ([s[x] for x in output] for s in scores), strict=True))
    return dict(
        predictions=[decisions(q, logs) for q in independent],
        calls=dict(engine.cost),
        seconds=time.monotonic() - t,
    )


def opened(engine, docs):
    raw = involution.read(engine, docs, transpose.VIEW)
    engine.cost.clear()
    t = time.monotonic()
    evidence = witness.counterfactuals(engine, docs, raw["rows"])
    choices = [
        dict(
            plain=row["plain"],
            transposed=row["transposed"],
            checked=witness.select(row, others),
            proposed=list(row["words"]),
            checked_alternatives=others,
        )
        for row, others in zip(raw["rows"], evidence, strict=True)
    ]
    return dict(predictions=choices, calls=dict(engine.cost), seconds=time.monotonic() - t, initial=raw)


def run(b):
    design = register()
    learners = transpose.methods(b)
    declared = transpose.eligible(b, "test", learners)
    examples = story.corpus()
    docs = story.open_docs(examples)
    engine = None
    for name in learners:
        dest = DEST / f"{name}.json"
        meta = dict(arm=name, weights=declared[name], study=freeze.hashof(design))
        if dest.is_file():
            assert freeze.load(dest)["identity"] == meta
            continue
        if engine is None:
            engine = involution.Reader(b, batch=transpose.BATCH)
        if engine.label != name:
            engine.set_weights(name)
        assert engine.label == name
        start = time.monotonic()
        menu = None
        if name.startswith("frozen"):
            menu = closed(engine, [item for e in examples for item in e.turns])
        responses = opened(engine, docs)
        record = dict(identity=meta, placement=engine.placement, closed=menu, open=responses)
        freeze.commit(dest, record)
        print(name, len(docs), round(time.monotonic() - start, 1), freeze.hashof(record), flush=True)


def summary(entries, baseline, checked):
    right = [int(all(x)) for x in entries]
    diff = [a - b for a, b in zip(right, baseline, strict=True)]
    lost, won = diff.count(-1), diff.count(1)
    if checked:
        assert lost == 0
    return dict(
        n=len(right),
        both=sum(right),
        original=sum(x[0] for x in entries),
        swapped=sum(x[1] for x in entries),
        gained=won,
        lost=lost,
    )


def evaluate(b):
    design = register()
    learners = transpose.methods(b)
    declared = transpose.eligible(b, "test", learners)
    examples = story.corpus()
    eligible = [e for e in examples if e.status == "reversible"]
    results = {}
    for name in learners:
        dest = DEST / f"{name}.json"
        obj = freeze.load(dest)
        assert obj["identity"] == dict(arm=name, weights=declared[name], study=freeze.hashof(design))
        row = dict(input=freeze.hashof(obj))
        if obj["closed"]:
            closed_rows = obj["closed"]["predictions"]
            assert len(closed_rows) == 2 * len(examples)
            cols = {}
            for method in CLOSED:
                cols[method] = [
                    [int(closed_rows[2 * i + j][method] == y) for j, y in enumerate(e.correct)]
                    for i, e in enumerate(examples)
                ]
            row["closed"] = {}
            for part in ("all", "reversible", "other"):
                group = [
                    i
                    for i, e in enumerate(examples)
                    if part == "all" or (e.status == "reversible") == (part == "reversible")
                ]
                baseline = [int(all(cols["orders"][i])) for i in group]
                row["closed"][part] = {k: summary([v[i] for i in group], baseline, False) for k, v in cols.items()}
                print(name, "closed", part, len(group), [v["both"] for v in row["closed"][part].values()])
            assert all(
                all(z) or not any(z)
                for k in ("exchange", "both")
                for e, z in zip(examples, cols[k], strict=True)
                if e.status == "reversible"
            )
        opened_rows = obj["open"]["predictions"]
        assert len(opened_rows) == 2 * len(eligible)
        cols = {}
        for method in OPEN:
            cols[method] = [
                [
                    int(opened_rows[2 * i + j][method] == q.options[y].split()[-1])
                    for j, (q, y) in enumerate(zip(e.turns, e.correct, strict=True))
                ]
                for i, e in enumerate(eligible)
            ]
        baseline = [int(all(r)) for r in cols["plain"]]
        row["open"] = {k: summary(v, baseline, k == "checked") for k, v in cols.items()}
        print(name, "open", len(baseline), *[(x["both"], x["gained"], x["lost"]) for x in row["open"].values()])
        results[name] = row
    freeze.commit(DEST / f"summary-{b}.json", dict(plan=freeze.hashof(design), results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register", "run", "evaluate"))
    p.add_argument("size", type=int, nargs="?", choices=(4, 8))
    a = p.parse_args()
    if a.phase == "register":
        register()
    elif a.phase == "run":
        run(a.size)
    else:
        evaluate(a.size)
