"""Local rendering and lexical admission of synthetic voice memos.

Draws go into per-block immutable files. Selection never uses a system
answer, model confidence or correctness estimate. Keep literal substitutes
and the selection masks so that all-design and no-rescue estimates coexist.
"""

import argparse
import time
from collections import Counter
from functools import lru_cache

from . import memos as m
from .assessment import identity
from .freeze import commit, hashof, load
from .reviewer import Reader

CHUNK = 384


def protocol(write=False):
    path = m.ROOT / "writer.json"
    data = dict(
        source=m.check(),
        code=identity(__file__),
        chunk=CHUNK,
        model=m.GEN,
        seed=404,
        choice="first lexically valid, with a different string for the second recording if possible",
        fail="literal version for that section only, report all replacements",
    )
    if write and not path.exists():
        assert not list(m.ROOT.glob("*/drafts*"))
        commit(path, data)
    assert load(path) == data
    return hashof(data)


def batch_indices(items):
    for j in range(0, len(items), CHUNK):
        yield j, items[j : j + CHUNK]


def where(part, j):
    return m.ROOT / part / "drafts" / f"{j:05d}.json"


def tag(stamp, part, rows):
    return dict(protocol=stamp, part=part, prompts=hashof(rows), n=len(rows))


def verify(stamp, part, rows, record):
    assert record["tag"] == tag(stamp, part, rows)
    assert len(record["entries"]) == len(rows) and record["seconds"] > 0
    for r, y in zip(rows, record["entries"], strict=True):
        assert r["seed"] == y["seed"] and 0 < y["input"] <= 1536 - m.CAP and y["generated"] <= m.CAP


def compose(stamp, engine, part):
    from vllm import SamplingParams

    for offset, rows in batch_indices(m.prompts(part)):
        file = where(part, offset)
        if file.exists():
            verify(stamp, part, rows, load(file))
            continue
        ids = [engine.encode(x["prompt"]) for x in rows]
        settings = [SamplingParams(max_tokens=m.CAP, temperature=m.TEMP, seed=x["seed"], detokenize=True) for x in rows]
        t = time.monotonic()
        bundle = engine.model.generate([dict(prompt_token_ids=x) for x in ids], settings, use_tqdm=False)
        secs = time.monotonic() - t
        outputs = []
        for item, r, x in zip(bundle, rows, ids, strict=True):
            assert list(item.prompt_token_ids) == x
            z = item.outputs[0]
            outputs.append(
                dict(
                    seed=r["seed"],
                    text=z.text.strip(),
                    input=len(x),
                    generated=len(z.token_ids),
                    finish=z.finish_reason,
                )
            )
        doc = dict(tag=tag(stamp, part, rows), machine=engine.location, seconds=secs, entries=outputs)
        verify(stamp, part, rows, doc)
        commit(file, doc)
        print("wrote", part, offset, len(rows), round(secs, 2), flush=True)


def choose(d, results):
    assert len(results) == len(m.SECTIONS) * m.DRAWS
    raw = m.literal(d)
    text = []
    mask = []
    for j, k in enumerate(m.SECTIONS):
        choices = [
            (i, item["text"])
            for i, item in enumerate(results[j * m.DRAWS : (j + 1) * m.DRAWS])
            if item["finish"] == "stop" and m.acceptable(d, k, item["text"])
        ]
        if j == 1:
            different = [z for z in choices if z[1] != text[0]]
            if different:
                choices = different
        i, s = choices[0] if choices else (-1, raw[j])
        mask.append(i)
        text.append(s)
    m.structure(d, text)
    return dict(text=text, chosen=mask, subject=d.subject)


def arrange(stamp, part):
    raw = []
    used = []
    for j, rows in batch_indices(m.prompts(part)):
        path = where(part, j)
        doc = load(path)
        verify(stamp, part, rows, doc)
        used.append(identity(str(path)))
        raw.extend(doc["entries"])
    span = len(m.SECTIONS) * m.DRAWS
    assert len(raw) == len(m.designs(part)) * span
    selected = [choose(d, raw[j * span : (j + 1) * span]) for j, d in enumerate(m.designs(part))]
    counts = {
        k: {str(a): v for a, v in sorted(Counter(r["chosen"][i] for r in selected).items())}
        for i, k in enumerate(m.SECTIONS)
    }
    info = dict(
        part=part,
        read=used,
        complete=sum(min(row["chosen"]) >= 0 for row in selected),
        counts=counts,
        stamp=stamp,
        rows=selected,
    )
    commit(m.ROOT / part / "selection.json", info)
    print("assembled", part, info["complete"], counts, hashof(info), flush=True)


@lru_cache(None)
def matrix(part, surface):
    assert surface in m.ALLOWED
    selected = load(m.ROOT / part / "selection.json")
    assert selected["stamp"] == protocol() and selected["part"] == part
    assert [identity(str(where(part, i))) for i, _ in batch_indices(m.prompts(part))] == selected["read"]
    records = []
    for d, s in zip(m.designs(part), selected["rows"], strict=True):
        assert d.subject == s["subject"]
        text = s["text"] if surface == "authored" else m.literal(d)
        m.structure(d, text)
        records.extend(m.block(d, text))
    return records


def preflight():
    reader = Reader(m.GEN, check=True)
    for part in m.N:
        rows = m.prompts(part)
        counts = [len(reader.encode(r["prompt"])) for r in rows]
        assert max(counts) + m.CAP < 1536
        print("prompts", part, len(counts), max(counts), len(set(x["seed"] for x in rows)), flush=True)
        for d in m.designs(part):
            a = choose(d, [dict(finish="length", text="") for _ in range(m.DRAWS * 3)])
            assert a["text"] == list(m.literal(d)) and a["chosen"] == [-1] * 3
            b = choose(d, [dict(finish="stop", text=x) for x in m.literal(d) for _ in range(m.DRAWS)])
            assert b["chosen"] == [0] * 3


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("register", "produce", "assemble", "check"))
    p.add_argument("parts", nargs="*", default=list(m.N))
    a = p.parse_args()
    assert set(a.parts) <= set(m.N) and len(set(a.parts)) == len(a.parts)
    if a.action == "register":
        preflight()
    step = protocol(a.action == "register")
    print("memo writer", step, flush=True)
    if a.action == "produce":
        writer = Reader(m.GEN)
        for part in a.parts:
            compose(step, writer, part)
            arrange(step, part)
    if a.action == "assemble":
        for part in a.parts:
            arrange(step, part)
