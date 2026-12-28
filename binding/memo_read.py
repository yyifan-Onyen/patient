"""Frozen reads from one visible memo problem. No labels or private design fields.

The calls can be packed in any order. All candidates and arithmetic for
each decision use only that request. Log probabilities always refer to
complete lower-case token sequences, with no stop or punctuation factor.
"""

import itertools
import math
import time
from dataclasses import asdict

from . import involution as local
from . import memo_search as search
from . import memo_trust as trust
from . import memos
from .freeze import hashof

STAGES = ("status", "find", "ordinary", "full")
DETAIL = ("independent", "distinct", "contrast", "first_pair", "exact", "protected")
TRUST = ("start", "last", "lexical", "once", "order", "rename", "polarity", "balanced")


def public(row, stage):
    """Intentionally reduce a Public object to the fields each component sees."""
    assert isinstance(row, memos.Public)
    if stage == "status":
        return trust.Statement(row.labels, row.status)
    if stage == "full":
        return (row.joint(), row.joint((1, 0)))
    assert stage in ("find", "ordinary")
    return search.Notes(row.local(0), row.local(1))


def key(row):
    return hashof([asdict(t) for t in row] if isinstance(row, tuple) else asdict(row))


def choices(reader, rows):
    texts = [text for row in rows for text in trust.prompts(row)]
    tok = reader.tok
    ids = [
        tok.apply_chat_template(
            [dict(role="user", content=p)], enable_thinking=False, add_generation_prompt=True, tokenize=False
        )
        for p in texts
    ]
    tokens = [tok.encode(p, add_special_tokens=False) for p in ids]
    a, b = (reader.encode(c, False) for c in ("A", "B"))
    assert len(a) == len(b) == 1 and a != b
    pair = (a[0], b[0])
    values = reader.logps(tokens, [pair] * len(tokens))
    joint = [[x[t] for t in pair] for x in values]
    n = len(trust.AXES)
    return [
        dict(scores=result, out=trust.decide(row, result))
        for i, row in enumerate(rows)
        if (result := joint[i * n : (i + 1) * n])
    ]


def prefixes(engine, texts, lists, view):
    """Exact likelihoods, including all tokenization branches, with shared prefix requests."""
    assert len(texts) == len(lists) > 0
    prompts = []
    paths = []
    out = [{} for _ in texts]
    active = {}
    for i, (d, words) in enumerate(zip(texts, lists, strict=True)):
        prompt, space = local.prompt(engine.tok, d, view)
        assert len(set(words)) == len(words) >= 2 and set(words) <= set(d.candidates())
        code = {w: engine.encode(w, space) for w in words}
        assert len(set(code.values())) == len(code)
        prompts.append(prompt)
        paths.append(code)
        active[(i, ())] = (tuple(words), 0.0)
    while active:
        pending = []
        offers = []
        for (i, pref), (words, _score) in active.items():
            pending.append(prompts[i] + list(pref))
            offers.append(tuple(sorted({paths[i][w][len(pref)] for w in words})))
        reply = engine.logps(pending, offers)
        latter = {}
        for ((i, pref), (words, current)), scores in zip(active.items(), reply, strict=True):
            for word in words:
                path = paths[i][word]
                assert path[: len(pref)] == pref
                end = path[len(pref)]
                full = current + scores[end]
                assert math.isfinite(full) and full <= 0
                extended = (*pref, end)
                if extended == path:
                    out[i][word] = full
                else:
                    group, seen = latter.setdefault((i, extended), ([], full))
                    assert seen == full
                    group.append(word)
        active = latter
    assert all(set(o) == set(candidates) for o, candidates in zip(out, lists, strict=True))
    return out


def orientations(x):
    return list(zip(x[::2], x[1::2], strict=True))


def protect(notes, result, mirror):
    chosen = result["distinct"]
    changed = notes.swap(*chosen)
    assert changed.swap(*chosen) == notes
    z = search.upper(changed.pool(), mirror)[0]
    agreed = set(z.pair) == set(chosen)
    # First_pair never changes the unordered pair. A success on both
    # versions implies agreement on that pair. Abandon it only otherwise.
    method = "first_pair" if agreed else "exact"
    return dict(protected=result[method], stable=agreed, mirrored=list(z.pair))


def find(engine, notes, view):
    flat = [d for n in notes for d in n.both()]
    terms = [n.pool() for n in notes for _ in range(2)]
    orig = orientations(prefixes(engine, flat, terms, view))
    before = dict(engine.cost)
    first = []
    counts = []

    def oracle(texts, pairs):
        if not first:
            assert len(texts) == 2 * len(notes)
            proposal = prefixes(engine, texts, terms, view)
            first.extend(orientations(proposal))
            pairs_out = [{w: r[w] for w in pair} for r, pair in zip(proposal, pairs, strict=True)]
        else:
            pairs_out = prefixes(engine, texts, pairs, view)
        counts.append(dict(active=len(texts) // 2, cost=dict(engine.cost)))
        return pairs_out

    events = search.run(notes, orig, oracle)
    output = []
    for item, report, other in zip(notes, events, first, strict=True):
        result = search.verify(report, item.pool())
        record = dict(search=report, mirror=list(other), audit=protect(item, result, other))
        validate("find", item, record)
        output.append(record)
    return output, dict(before=before, rounds=counts)


def validate(stage, row, report):
    """Replay the discrete computation from scores with explicit public tie order."""
    if stage == "status":
        out = trust.decide(row, report["scores"])
        assert out == report["out"] and tuple(out) == TRUST and set(out.values()) <= {0, 1}
        return out
    if stage == "find":
        info = report["search"]
        result = search.verify(info, row.pool())
        for m, r in zip(report["mirror"], info["trace"][0]["replies"], strict=True):
            assert set(m) == set(row.pool()) and r == {w: m[w] for w in info["trace"][0]["pair"]}
        audit = protect(row, result, report["mirror"])
        assert audit == report["audit"]
        result.update(audit)
        return {method: result[method] for method in DETAIL}
    assert len(report) == 2
    docs = row.both() if stage == "ordinary" else row
    out = {}
    for d, r in zip(docs, report, strict=True):
        words = r["words"]
        assert len(set(words)) == 2 and set(words) <= set(d.candidates())
        assert [x for x in d.candidates() if x in words] == words
        search.validate(words, (r["observed"], r["intervention"]))
        assert local.combine(words, r["observed"], r["intervention"]) == r
        for k in ("plain", "transposed"):
            out.setdefault(k, []).append(r[k])
    return out


def apply(engine, stage, items, view):
    engine.cost.clear()
    start = time.monotonic()
    if stage == "status":
        result = choices(engine, items)
        meta = dict(cost=dict(engine.cost))
    elif stage == "find":
        result, meta = find(engine, items, view)
        meta["cost"] = dict(engine.cost)
    else:
        assert stage in ("ordinary", "full")
        docs = list(itertools.chain.from_iterable(d.both() if stage == "ordinary" else d for d in items))
        meta = local.read(engine, docs, view)
        result = [list(x) for x in orientations(meta.pop("rows"))]
    assert len(result) == len(items)
    for sample, report in zip(items, result, strict=True):
        validate(stage, sample, report)
    return result, dict(elapsed=time.monotonic() - start, **meta)
