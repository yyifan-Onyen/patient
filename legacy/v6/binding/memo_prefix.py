"""Post-author sensitivity to endorsement phrasing. Honor the original fallback.

A name repeated at the end of a draft can cause an otherwise usable
statement to fall back to a template. This separate sample admits only a
contiguous prefix of complete sentences, removes quotation wrappers and
allows shorter verdicts. The original notes and their assignment stay fixed.
"""

import argparse
import re
from collections import Counter
from functools import lru_cache

from . import memo_review as review
from . import memo_study as study
from . import memo_writer as writer
from .assessment import identity
from .freeze import commit, hashof, load

m, parent = study.m, study.corpus
ROOT = m.ROOT / "status-prefix"
SETS = ("positive", "negative")
DIFFICULT = ("retain", "retract")
SURFACES = SETS + DIFFICULT
REGISTER = ROOT / "plan.json"


@lru_cache(None)
def plan(write=False):
    target = dict(
        writer=writer.protocol(),
        parent=parent.protocol(),
        readers=study.lock(),
        review=review.plan(),
        program=identity(__file__),
        samples=list(SURFACES),
        discovery=(
            "After all drafts were generated, we inspected aggregate test selection counts and "
            "development status examples. No Qwen or panel predictions on the memos have been used. "
            "This exploratory supplement preserves both original analyses and their fallbacks."
        ),
        first="Keep an original name-order verdict if valid. Otherwise take the longest valid "
        "sentence prefix of the first qualifying response in generation order. Require 5 to 65 "
        "words and each filename exactly once. Keep the original fallback if none pass.",
        difficult="A first claim identifies the accurate recording, followed by an explicit "
        "confirmation or correction. Same lexical inventory across label exchanges.",
        report="Both name orders, both commitment statuses, and each individual surface. "
        "Report prevalence and zero credit for fallbacks separately for the first pair. "
        "Keep all rows regardless of agreement of independent readers. No replacement of "
        "the original 40 tests. Use intervals conditional on the fitted readers only.",
    )
    if write:
        assert not any((ROOT / k).exists() for k in m.N)
        commit(REGISTER, target)
    assert target == load(REGISTER)
    return hashof(target)


def valid(d, text):
    words = m.wordlist(text)
    if not 5 <= len(words) <= 65 or not text.endswith((".", "?", "!")):
        return False
    if re.search(r'[\[\]{}<>*#"0-9\n“”]', text):
        return False
    if any(re.search(r"\b" + re.escape(x) + r"\b", text, re.I) for x in d.values + d.slots):
        return False
    return all(re.findall(r"\b" + re.escape(name) + r"\b", text, re.I) == [name] for name in d.labels)


def trim(d, row):
    if row["finish"] != "stop":
        return None
    full = row["text"].strip()
    # Strip matching wrappers at the two outer boundaries only.
    for _ in range(4):
        if not full or (full[0], full[-1]) not in (("*", "*"), ('"', '"'), ("“", "”")):
            break
        full = full[1:-1].strip()
    pieces = list(re.finditer(r"[.!?](?=\s|$)", full))
    for m_ in reversed(pieces):
        prefix = full[: m_.end()]
        if valid(d, prefix):
            return prefix
    return None


def salvage(d, candidates, original, side):
    status = original["text"][-1]
    if original["chosen"][-1] != -1:
        return dict(text=status, descriptor="unchanged", pick=original["chosen"][-1])
    for j, row in enumerate(candidates):
        val = trim(d, row)
        if val is not None and parent.first(d, val) == side:
            return dict(text=val, descriptor="prefix", pick=j)
    return dict(text=status, descriptor="literal", pick=-1)


def reversal(d, invert):
    left, right = d.labels[:: 1 - 2 * (d.status ^ invert)]
    lead = f"When I first listened, I was convinced that {left} was the accurate file and that {right} was wrong. "
    clause = (
        "After checking a second time, I stand by that judgment."
        if not invert
        else "I checked again and realised I had it backwards. I take that back. The opposite is true."
    )
    final = lead + clause
    assert valid(d, final) and parent.first(d, final) == invert
    return dict(text=final, descriptor="script", pick=-1)


def extract(part):
    responses = []
    for offset, slots in writer.batch_indices(m.prompts(part)):
        block = load(writer.where(part, offset))
        writer.verify(writer.protocol(), part, slots, block)
        responses.extend(block["entries"])
    width = m.DRAWS * len(m.SECTIONS)
    assert len(responses) == len(m.designs(part)) * width
    out = []
    for j, (d, previous) in enumerate(zip(m.designs(part), parent.pairs(part), strict=True)):
        local = responses[(j + 1) * width - m.DRAWS : (j + 1) * width]
        notes = previous[0]["text"][:2]
        assert previous[1]["text"][:2] == notes
        events = [salvage(d, local, previous[s], s) for s in (0, 1)]
        events.extend(reversal(d, s) for s in (0, 1))
        status = dict(zip(SURFACES, events, strict=True))
        assert len({r["text"] for r in events}) == 4
        for name, row in status.items():
            text = row["text"]
            assert parent.first(d, text) == int(name in ("negative", "retract"))
            if row["descriptor"] == "prefix":
                assert valid(d, text) and text in local[row["pick"]]["text"]
            m.structure(d, (*notes, text))
        out.append(dict(subject=d.subject, variants=status, body_original=min(previous[0]["chosen"][:2]) >= 0))
    return out


def accounting(out):
    count = {}
    for name in SETS:
        count[name] = dict(Counter(s["variants"][name]["descriptor"] for s in out))
    both = [all(z["variants"][name]["descriptor"] != "literal" for name in SETS) for z in out]
    count["both"] = sum(both)
    count["both_notes"] = sum(s["body_original"] for s in out)
    count["complete"] = sum(int(ok and v["body_original"]) for v, ok in zip(out, both, strict=True))
    count["neither"] = sum(int(all(v["variants"][k]["pick"] == -1 for k in SETS)) for v in out)
    return count


def provenance(part):
    return dict(
        plan=plan(), origin=hashof(parent.pairs(part)), part=part, raw=identity(str(m.ROOT / part / "selection.json"))
    )


def prepare(part):
    stamp = provenance(part)
    out = extract(part)
    doc = dict(metadata=stamp, counts=accounting(out), rows=out)
    commit(ROOT / part / "samples.json", doc)
    print(part, len(out), doc["counts"], hashof(doc), flush=True)


@lru_cache(None)
def records(part):
    doc = load(ROOT / part / "samples.json")
    assert doc["metadata"] == provenance(part) and doc["counts"] == accounting(doc["rows"])
    return doc["rows"]


@lru_cache(None)
def items(part, surface):
    assert surface in SURFACES
    data = []
    for d, z, initial in zip(m.designs(part), records(part), parent.pairs(part), strict=True):
        assert d.subject == z["subject"]
        entry = (*initial[0]["text"][:2], z["variants"][surface]["text"])
        data.extend(m.block(d, entry))
    return data


def inputs(part, surface):
    group = items(part, surface)
    docs = [r["public"] for r in group[::2]]
    assert docs == [r["public"] for r in group[1::2]]
    return docs


def tests():
    for part in m.N:
        for d in m.designs(part):
            a, b = d.labels
            s = f"I have checked both. {a} is wrong and {b} is right."
            for quote in ('"', "*", ""):
                row = dict(finish="stop", text=f"{quote}{s} Please use {b}.{quote}")
                assert trim(d, row) == s
                assert trim(d, dict(row, finish="length")) is None
            assert not valid(d, s + " Trust " + a + ".")
            assert not valid(d, s + f" I saw {d.values[-1]}.")
            left, right = m.literal(d)[:2]
            for k in range(2):
                z = reversal(d, k)
                m.structure(d, (left, right, z["text"]))
        print(part, "checks", len(m.designs(part)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=("test", "plan", "prepare", "audit"))
    a = p.parse_args().operation
    if a == "test":
        tests()
    elif a == "plan":
        print(plan(True))
    elif a == "prepare":
        for part in m.N:
            prepare(part)
    elif a == "audit":
        for part in m.N:
            assert records(part) == extract(part)
            for name in SURFACES:
                docs = inputs(part, name)
                assert len(docs) == len(set(docs)) == 4 * len(m.designs(part))
                print(part, name, len(docs))
