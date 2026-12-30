"""Re-evaluate every structurally eligible draft before filtering for recoverability."""

import argparse
import os
import time
from dataclasses import asdict
from functools import lru_cache

from . import prose, screen_words, transpose
from .assessment import identity
from .freeze import attest, commit, design, hashof, load, validate
from .involution import Input, best_two, prompt
from .sample import OUT, model

ROOT = OUT / "all-drafts"
SPLITS = ("dev", "test")
SHARDS = {4: 2, 8: 3}
UNIT = 192


@lru_cache(None)
def data(part):
    designs = {q["id"]: q for q in prose.designs() if q["split"] == part}
    out = []
    for r in prose.population():
        if r["id"] not in designs:
            continue
        entry = designs[r["id"]]
        q = "Let me confirm that " + r["query"] + "."
        doc = Input(entry["life"], entry["style"], r["history"], q)
        assert set(r["choices"]) <= set(doc.candidates())
        out.append((r, doc))
    out.sort(key=lambda z: (z[0]["id"], z[0]["draw"], z[0]["h"]))
    assert len(out) == 2 * {"dev": 1194, "test": 4783}[part]
    assert len({(r["id"], r["draw"], r["h"]) for r, _ in out}) == len(out)
    for j in range(0, len(out), 2):
        (r, doc), (s, other) = out[j : j + 2]
        assert (r["id"], r["draw"], 0, 1) == (s["id"], s["draw"], r["h"], s["h"])
        assert doc.swap(*r["choices"]) == other and other.swap(*s["choices"]) == doc
    rows, docs = transpose.inputs(part, "prose")
    haystack = {(r["id"], doc, r["target"]) for r, doc in out}
    assert all((r["group"], d, r["target"]) in haystack for r, d in zip(rows[::2], docs, strict=True))
    return out


def units(b, part, shard):
    assert part in SPLITS and shard in range(SHARDS[b])
    raw = data(part)
    for j, off in enumerate(range(0, len(raw), 2 * UNIT)):
        if j % SHARDS[b] == shard:
            yield j, raw[off : off + 2 * UNIT]


def files():
    return {
        n: identity("binding/" + n + ".py")
        for n in (
            "screen_words",
            "screen_study",
            "involution",
            "transpose",
            "prose",
            "sample",
            "task",
            "assessment",
            "transfer",
        )
    }


def scope():
    return dict(
        design=hashof(design()),
        files=files(),
        original=hashof(transpose.plan()),
        inputs={part: hashof([dict(raw=x, message=asdict(y)) for x, y in data(part)]) for part in SPLITS},
        source_votes={j: identity(str(prose.STORE / (j + ".jsonl"))) for j in ("granite", "q14")},
        selection={p: identity(str(prose.STORE / (p + ".jsonl"))) for p in SPLITS},
        readers={str(b): identity(str(attest(str(b)))) for b in SHARDS},
        shards={str(b): n for b, n in SHARDS.items()},
        unit=UNIT,
        readout=["plain", "complete", "transposed"],
        backend="transformers SDPA BF16 CPU, fixed padded blocks",
        note="Extension after dev errors and selected 4B diagnostics. No change to the original study.",
        estimand="For a design with any jointly screened draft, compare uniform eligible vs uniform passing drafts. "
        "One design one vote within each person. Use paired people for intervals. Report no-pass designs.",
        endpoints="Frozen word prefix joint, single-word EOS joint and original exchange joint on the same drafts. "
        "Use supplied reference options only in a separate oracle restriction after open inference.",
        contrast="Also contrast selected against eligible and phrase recoverability against loss to distractors. "
        "Report screening by one model family at a time on common designs.",
    )


@lru_cache(None)
def locked():
    value = load(ROOT / "plan.json")
    assert value == scope()
    return hashof(value)


def path(b, part, j):
    return ROOT / part / str(b) / f"block-{j:03}.json"


def meta(b, part, j, docs):
    return dict(plan=locked(), b=b, part=part, j=j, public=hashof([asdict(d) for d in docs]), n=len(docs))


def oracle(engine, docs, options):
    """Upper envelope for a fixed scoring function, using reference pairs."""
    engine.cost.clear()
    pairs = [[w for w in d.candidates() if w in spec] for d, spec in zip(docs, options, strict=True)]
    assert all(len(p) == 2 for p in pairs)
    restricted = best_two(engine, docs, "word", pairs)
    contexts = [prompt(engine.tok, d, "word")[0] for d in docs]
    paths = [{w: engine.encode(w, False) for w in pair} for pair in pairs]
    closed = screen_words.exact(engine, contexts, paths, restricted)
    result = []
    for (_, z), c in zip(restricted, closed, strict=True):
        result.append(dict(plain=max(z, key=z.__getitem__), complete=c["complete"]))
    return result, dict(engine.cost)


def collect(b, shard):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and __debug__
    engine = None
    for part in SPLITS:
        if part == "test":
            validate(b, "core")
        for j, records in units(b, part, shard):
            p = path(b, part, j)
            docs = [y for _, y in records]
            header = meta(b, part, j, docs)
            if p.exists():
                assert load(p)["meta"] == header
                continue
            if engine is None:
                print("loading", b, shard, model(b), locked(), flush=True)
                engine = screen_words.Frozen(b)
            print("begin", part, b, j, len(records), flush=True)
            start = time.monotonic()
            results, cost = screen_words.predict(engine, docs)
            options = [r["choices"] for r, _ in records]
            upper, cost["oracle"] = oracle(engine, docs, options)
            for (raw, _), row, bound in zip(records, results, upper, strict=True):
                for k in ("plain", "complete"):
                    if row[k] in raw["choices"]:
                        assert bound[k] == row[k]
            elapsed = time.monotonic() - start
            commit(p, dict(meta=header, rows=results, oracle=upper, cost=cost, seconds=elapsed))
            print(
                "saved",
                part,
                b,
                j,
                len(records),
                round(elapsed, 2),
                "padded",
                sum(m["padded"] for m in cost.values()),
                flush=True,
            )


def checks():
    screen_words.check()
    from transformers import AutoTokenizer

    for b, count in SHARDS.items():
        tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
        for part in SPLITS:
            flat = [pair for k in range(count) for pair in units(b, part, k)]
            examples = [r for _, unit in sorted(flat) for r in unit]
            assert examples == data(part)
            vocab = {w for _, d in examples for w in d.candidates()}
            ids = {w: tok.encode(w, add_special_tokens=False) for w in vocab}
            assert all(0 < len(seq) <= 24 and tok.decode(seq).strip() == w for w, seq in ids.items())
            long = max(len(prompt(tok, d, "word")[0]) for _, d in examples)
            assert long + max(map(len, ids.values())) < screen_words.LIMIT
            print(b, part, len(examples), len(vocab), long, len(flat), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "register", "collect", "verify"))
    cli.add_argument("--size", type=int, choices=tuple(SHARDS))
    cli.add_argument("--shard", type=int)
    a = cli.parse_args()
    if a.action in ("check", "register"):
        checks()
        if a.action == "register":
            if not (ROOT / "plan.json").exists():
                assert not list(ROOT.glob("*/*/block-*.json"))
            commit(ROOT / "plan.json", scope())
            print(locked())
    elif a.action == "collect":
        collect(a.size, a.shard)
    else:
        print(locked())
