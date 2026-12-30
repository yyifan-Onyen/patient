"""Minimal pairs for reconstructing the bindings in conflicting recordings.

Two records disagree at two of three roles. Within a record the word order
of all three roles and all three values is held fixed across the two
versions. The set of roles and the set of values are public. Their original
pairing, all randomization choices and the other version are private.
"""

import itertools
import random
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from . import memos as old
from .freeze import hashof
from .involution import TOKEN, Input
from .sample import OUT, seed

ROOT = OUT / "voice-scope"
SIZES = (4, 8)
PERMS = tuple(itertools.permutations(range(3)))
SHAPES = ("reference", "aside", "index", "revision")
N = {"dev": 20, "new": 96}
FAMILIES = old.FAMILIES

# A variant is zero when the first role mentioned takes the first printed
# value. None of the strings is supplied as a rule to a model.
PAIRS = {
    "sticker": (
        (
            "I put stickers on my {a} and my {b}. The sticker on the former was {u} and the one on the latter was {v}.",
            "I put stickers on my {a} and my {b}. The sticker on the latter was {u} and the one on the former was {v}.",
        ),
        (
            "On my {a}, if we skip my {b} for a moment, the sticker was {u}. The one we skipped was {v}.",
            "If we skip my {a} for a moment, the sticker on my {b} was {u}. The one we skipped was {v}.",
        ),
        (
            "I put a star sticker on my {a} and a heart sticker on my {b}. The star was {u} and the heart was {v}.",
            "I put a star sticker on my {a} and a heart sticker on my {b}. The heart was {u} and the star was {v}.",
        ),
        (
            "I wrote down the sticker colors for my {a} and my {b}, in that order, as {u} and {v}. "
            "I checked the list. I had the order right.",
            "I wrote down the sticker colors for my {a} and my {b}, in that order, as {u} and {v}. "
            "I checked the list. I had the two colors in reverse order.",
        ),
    ),
    "surface": (
        (
            "I put away my {a} and my {b}. I left the former on the {u} and the latter on the {v}.",
            "I put away my {a} and my {b}. I left the latter on the {u} and the former on the {v}.",
        ),
        (
            "My {a}, if we skip my {b} for a moment, was on the {u}. I left the item we skipped on the {v}.",
            "If we skip my {a} for a moment, my {b} was on the {u}. I left the item we skipped on the {v}.",
        ),
        (
            "I gave my {a} a yellow tag and my {b} a pink tag. I left the item with the yellow tag on the {u} "
            "and the item with the pink tag on the {v}.",
            "I gave my {a} a yellow tag and my {b} a pink tag. I left the item with the pink tag on the {u} "
            "and the item with the yellow tag on the {v}.",
        ),
        (
            "I wrote down where I left my {a} and my {b}, in that order, as the {u} and the {v}. "
            "When I checked, both places were in the right order.",
            "I wrote down where I left my {a} and my {b}, in that order, as the {u} and the {v}. "
            "When I checked, the two places were in reverse order.",
        ),
    ),
    "meal": (
        (
            "For {a} and {b}, I had {u} at the former meal and {v} at the latter.",
            "For {a} and {b}, I had {u} at the latter meal and {v} at the former.",
        ),
        (
            "For {a}, leaving {b} aside for a moment, I had {u}. The meal I left aside was {v}.",
            "Leaving {a} aside for a moment, for {b} I had {u}. The meal I left aside was {v}.",
        ),
        (
            "I ate {a} indoors and {b} outdoors. I had {u} indoors and {v} outdoors.",
            "I ate {a} indoors and {b} outdoors. I had {u} outdoors and {v} indoors.",
        ),
        (
            "I had written down my {a} and my {b}, in that order, as {u} and {v}. "
            "I checked with my friend. I had those two foods in the right order.",
            "I had written down my {a} and my {b}, in that order, as {u} and {v}. "
            "I checked with my friend. I had those two foods in reverse order.",
        ),
    ),
    "activity": (
        (
            "Looking back at {a} and {b}, I spent time {u} on the former day and {v} on the latter.",
            "Looking back at {a} and {b}, I spent time {u} on the latter day and {v} on the former.",
        ),
        (
            "On {a}, leaving {b} aside for a moment, I spent time {u}. On the day I left aside I spent time {v}.",
            "Leaving {a} aside for a moment, on {b} I spent time {u}. On the day I left aside I spent time {v}.",
        ),
        (
            "I spent {a} with my brother and {b} with my cousin. "
            "I spent time {u} with my brother and {v} with my cousin.",
            "I spent {a} with my brother and {b} with my cousin. "
            "I spent time {u} with my cousin and {v} with my brother.",
        ),
        (
            "I wrote down my activities for {a} and {b}, in that order, as {u} and {v}. "
            "I checked my calendar. The activities were in the right order.",
            "I wrote down my activities for {a} and {b}, in that order, as {u} and {v}. "
            "I checked my calendar. The activities were in reverse order.",
        ),
    ),
}
REVERSE = {
    "sticker": "the {w} sticker was on your ___",
    "surface": "you left your ___ on the {w}",
    "meal": "you had {w} for ___",
    "activity": "you spent time {w} on ___",
}


@dataclass(frozen=True)
class Reading:
    """Public data for one independent decision. No version or row ID."""

    notes: tuple[str, str]
    roles: tuple[str, str, str]
    words: tuple[str, str, str]
    question: str
    inverse: str

    def canonical(self):
        # Index every value by its position of first mention in the first
        # note. All six globally renamed datasets have the same canonical
        # public input. Tie-breaking in this coordinate system is equivariant.
        return tuple(w for w in old.wordlist(self.notes[0]) if w in self.words)

    def realize(self, perm):
        assert perm in PERMS
        names = self.canonical()
        mapping = {x: self.words[perm[i]] for i, x in enumerate(names)}
        assert set(mapping) == set(mapping.values()) == set(self.words)

        def sub(m):
            return mapping.get(m.group(), m.group())

        notes = tuple(TOKEN.sub(sub, n) for n in self.notes)
        out = Reading(notes, self.roles, self.words, self.question, self.inverse)
        assert out.canonical() == tuple(self.words[k] for k in perm)
        return out

    def prompts(self):
        for i, n in enumerate(self.notes):
            for direction, names, values in (
                ("role", self.roles, self.words),
                ("value", self.words, tuple(s.lower() for s in self.roles)),
            ):
                for j, k in enumerate(names):
                    query = self.question.format(s=k) if direction == "role" else self.inverse.format(w=k)
                    public = Input(old.LIFE, old.STYLE, n, query)
                    assert set(values) <= set(public.candidates())
                    yield i, direction, j, public, values


@dataclass(frozen=True)
class Item:
    visible: Reading
    target: tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Design:
    key: str
    family: str
    shapes: tuple[str, str]
    versions: tuple[Item, Item]


def sources(part, field):
    # Reconstruct exactly the unused part of the original pair pool.
    vals = old.BANK[field][0].split()
    pairs = list(itertools.combinations(vals, 2))
    random.Random(seed("voice-v1", field, "pairs")).shuffle(pairs)
    k = old.N["dev"] + old.N["test"]
    out = pairs[: N[part]] if part == "dev" else pairs[k:]
    assert len(out) == N[part]
    used = {tuple(sorted(d.values[:2])) for p in old.N for d in old.designs(p) if d.family == field}
    assert len(used) == k
    if part == "new":
        assert all(tuple(sorted(p)) not in used for p in out)
    return out


def roles_words(field, pair, r):
    vocab, role_set, _, _ = old.BANK[field]
    targets = list(pair)
    r.shuffle(targets)
    values = [*targets, r.choice([w for w in vocab.split() if w not in targets])]
    slots = r.sample(role_set.split(), 3)
    return slots, values


def group(code, field, pair, shapes):
    rng = random.Random(seed("voice-scope", code))
    slots, values = roles_words(field, pair, rng)
    s = tuple(sorted(slots))
    w = tuple(sorted(values))
    c, d = slots[2], values[2]
    third = old.BANK[field][2].format(s=c, w=d)
    # Vary the order in each file independently. Neither one is tied
    # to which recording makes a particular claim.
    layouts = [tuple(rng.randrange(2) for _ in range(3)) for _ in range(2)]
    versions = []
    for side in range(2):
        texts = []
        target = []
        for note, ((rs, vs, before), shape) in enumerate(zip(layouts, shapes, strict=True)):
            flip = side ^ note
            mapping = {slots[i]: values[j] for i, j in enumerate((flip, 1 - flip, 2))}
            target.append(tuple(w.index(mapping[x]) for x in s))
            a, b = slots[rs], slots[1 - rs]
            u, v = values[vs], values[1 - vs]
            pattern = rs ^ vs ^ flip
            assert mapping[a] == (u, v)[pattern] and mapping[b] == (v, u)[pattern]
            pair_text = PAIRS[field][SHAPES.index(shape)][pattern].format(a=a, b=b, u=u, v=v)
            texts.append(third + " " + pair_text if before else pair_text + " " + third)
        public = Reading(tuple(texts), s, w, old.BANK[field][3], REVERSE[field])
        versions.append(Item(public, tuple(target)))
    return Design(code, field, shapes, tuple(versions))


@lru_cache(maxsize=3)
def designs(part):
    rows = []
    for field in FAMILIES:
        bank = list(itertools.product(SHAPES, repeat=2))
        shapes = [bank[i % len(bank)] for i in range(N[part])]
        random.Random(seed("scope-v1", part, field, "order")).shuffle(shapes)
        for j, (pair, style) in enumerate(zip(sources(part, field), shapes, strict=True)):
            rows.append(group(f"{part}-{field}-{j:03d}", field, pair, style))
    return tuple(rows)


def content(note, r):
    bank = {s.lower() for s in r.roles + r.words}
    return tuple(w for w in old.wordlist(note) if w in bank)


def inspect_records(part):
    seen = set()
    records = designs(part)
    assert len(records) == len(FAMILIES) * N[part] == len({g.key for g in records})
    for g in records:
        x, y = g.versions
        assert x.visible.words == y.visible.words and x.visible.roles == y.visible.roles
        assert x.target == y.target[::-1] and x.target[0] != x.target[1]
        assert all(t in PERMS for t in x.target + y.target)
        assert sum(a == b for a, b in zip(*x.target, strict=True)) == 1
        for i in range(2):
            a, b = x.visible.notes[i], y.visible.notes[i]
            assert a != b and content(a, x.visible) == content(b, y.visible)
        for item in g.versions:
            public = item.visible
            for note in public.notes:
                assert sorted(content(note, public)) == sorted(z.lower() for z in public.words + public.roles)
                assert all(TOKEN.findall(note).count(w) == 1 for w in public.words + public.roles)
            for perm in PERMS:
                other = public.realize(perm)
                assert all(other.realize(p) == public.realize(p) for p in PERMS)
                assert other.notes not in seen
                seen.add(other.notes)
                assert len(list(other.prompts())) == 12
    counts = Counter((g.family, *g.shapes) for g in records)
    if part == "new":
        assert len(counts) == 64 and set(counts.values()) == {6}
    return dict(n=len(records), pairs=len(seen), digest=hashof([asdict(row) for row in records]))
