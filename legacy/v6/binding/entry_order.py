"""Alternative encodings of the same unpaired inventory.

Only the current history, its public inventory and a tokenizer are inputs.
Layout assigns a unique slot to every visible token. After contextualization
we discard all provisional tokens and restore both the IDs and slot order.
This exploratory study is distinct from the earlier locked carry comparisons.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import relation_store as links
from .freeze import hashof


@dataclass(frozen=True)
class Layout:
    ids: tuple
    slots: tuple
    extra: int
    moves: int


@dataclass(frozen=True)
class Place:
    term: str
    lo: int
    hi: int


def locate(text, offsets, groups):
    """Read inventory words left to right, including initial punctuation tokens."""
    common = " E[" not in text and all(group.subjects == groups[0].subjects for group in groups)
    last = 0
    locs = []

    def find(term):
        nonlocal last
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
        hit = pattern.search(text, last)
        if hit is None:
            raise ValueError((text[last:], term))
        last = hit.end()
        indices = [i for i, (lo, hi) in enumerate(offsets) if lo < hit.end() and hit.start() < hi]
        assert indices and indices == list(range(indices[0], indices[-1] + 1))
        return Place(term, indices[0], indices[-1] + 1)

    for i, g in enumerate(groups):
        subjects = locs[0][0] if i and common else tuple(find(w) for w in g.subjects)
        choices = tuple(find(w) for w in g.choices)
        assert len({w.term for w in choices}) == len(choices)
        locs.append((subjects, choices))
    places = set(w for pair in locs for parts in pair for w in parts)
    tokens = [j for w in places for j in range(w.lo, w.hi)]
    assert len(set(tokens)) == len(tokens)
    return locs


def plan(text, memory, tokenizer, misalign=False):
    groups = links.inventory_groups(memory)
    assert groups
    enc = tokenizer(memory, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    locs = locate(memory, enc["offset_mapping"], groups)
    align = [links.solve(text, g, "rotate" if misalign else "match") for g in groups]
    owner = defaultdict(list)
    cues = defaultdict(list)
    back = defaultdict(list)
    for group, (subjects, choices) in zip(align, locs, strict=True):
        values = {x.term: x for x in choices}
        for subject, target in zip(subjects, group.answers, strict=True):
            value = values[target]
            assert subject.lo < value.lo
            owner[value].append(subject)
            cues[value.lo].append("\n" + group.title + " of " + subject.term + " =")
            back[subject.lo].append("\n" + value.term + " is the " + group.title + " of")
    return ids, owner, cues, back


def rearrange(ids, owner):
    """Write each attribute next to its first associated subject. No new tokens."""
    after = defaultdict(list)
    moved = set()
    for obj, subjects in owner.items():
        i = min(x.hi - 1 for x in subjects)
        for j in range(obj.lo, obj.hi):
            assert j > i and j not in moved
            moved.add(j)
            after[i].append(j)
    order = []
    for i in range(len(ids)):
        if i not in moved:
            order.append(i)
            order.extend(after.get(i, ()))
    assert sorted(order) == list(range(len(ids)))
    where = [0] * len(ids)
    for i, j in enumerate(order):
        where[j] = i
    return Layout(tuple(ids[j] for j in order), tuple(where), 0, len(moved))


def annotate(tokenizer, ids, cues, back, style):
    """Prompts are encoded separately so that visible token IDs never fuse."""
    assert style in ("inline", "both", "before", "inverted", "headed", "plain")
    marks = {}
    for i in range(len(ids)):
        words = []
        if style in ("both", "inverted"):
            words.extend(back.get(i, ()))
        if style in ("inline", "both", "before"):
            words.extend(cues.get(i, ()))
        if style == "headed" and i in cues:
            for line in cues[i]:
                words.append(line.partition(" of ")[0] + " =")
        if words:
            marks[i] = []
            for word in words:
                marks[i].extend(tokenizer.encode(word, add_special_tokens=False))
    if style == "before":
        marks = {0: [v for data in marks.values() for v in data]}
    body = []
    where = []
    for i, v in enumerate(ids):
        body.extend(marks.get(i, ()))
        where.append(len(body))
        body.append(v)
    return Layout(tuple(body), tuple(where), len(body) - len(ids), 0)


def compile_plans(text, memory, tokenizer, keys):
    bank = {}
    output = {}
    for key in keys:
        style = key.removesuffix("-rotate")
        rotated = style != key
        if rotated not in bank:
            bank[rotated] = plan(text, memory, tokenizer, rotated)
        ids, owner, cues, back = bank[rotated]
        design = rearrange(ids, owner) if style == "weave" else annotate(tokenizer, ids, cues, back, style)
        assert sorted(design.slots)[0] >= 0 and max(design.slots) < len(design.ids)
        assert len(set(design.slots)) == len(design.slots) == len(ids)
        assert [design.ids[i] for i in design.slots] == ids
        assert len(design.ids) == len(ids) + design.extra
        if style != "weave":
            assert tuple(sorted(design.slots)) == design.slots
        if not design.extra:
            assert Counter(ids) == Counter(design.ids)
        output[key] = design
    return output


def plain_trace(design):
    return dict(
        order=hashof(design.slots),
        prefill=hashof(design.ids),
        extra=design.extra,
        moved=design.moves,
        visible=hashof([design.ids[i] for i in design.slots]),
    )


def audit(split, tokenizer, keys):
    """No model outputs or evaluation labels enter this integrity check."""
    from . import retention as data

    n = Counter()
    digest = []
    for pair in data.rows(split):
        memory = data.inventory(pair, data.native().rb)
        ids = tokenizer.encode(memory, add_special_tokens=False)
        for branch in data.BRANCHES:
            layouts = compile_plans(pair[branch]["history_text"], memory, tokenizer, keys)
            n.update(dict(histories=1, slots=len(ids)))
            for key, v in layouts.items():
                t = plain_trace(v)
                assert t["visible"] == hashof(ids)
                digest.append(t)
                if key.endswith("-rotate"):
                    other = layouts[key.removesuffix("-rotate")]
                    assert Counter(v.ids) == Counter(other.ids)
                if key == "before" and "inline" in layouts:
                    assert Counter(v.ids) == Counter(layouts["inline"].ids)
                n[key] += v.extra
    print(split, dict(n), hashof(digest), flush=True)
    return hashof(digest)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from .sample import model

    tok = AutoTokenizer.from_pretrained(model(4), local_files_only=True)
    for part in ("dev", "B", "nat"):
        audit(
            part,
            tok,
            (
                "plain",
                "weave",
                "weave-rotate",
                "inline",
                "inline-rotate",
                "before",
                "both",
                "both-rotate",
                "inverted",
                "headed",
            ),
        )
