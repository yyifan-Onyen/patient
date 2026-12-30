"""A prospective set of conflicting synthetic voice memos.

The input is precisely Public. The two record labels refer to different
recordings, never to a person. There is no interview metadata at inference.
A source changes along three axes: words in the recordings, words in the
confirmation, and a suggestion. All eight calls must succeed.
"""

import argparse
import itertools
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from .assessment import identity
from .freeze import attest, commit, hashof, load
from .involution import TOKEN, Input
from .sample import OUT, seed
from .task import cases
from .transfer import quoted

ROOT = OUT / "voice-memos"
N = {"dev": 20, "test": 160}
GEN = "mistral"
DRAWS = 4
TEMP = 0.78
CAP = 128
FAMILIES = ("sticker", "surface", "meal", "activity")
NAMES = {
    "dev": "Lark Tide Gull Cove Heron Pebble Moon Shell",
    "test": "Harbor Marsh Hill Field Rain Peak Meadow Sky Cloud Lake Brook Cliff Beach Coast Moss Breeze "
    "Stone Creek Dune Falls Ridge Trail Bay Summit Fern Mist Reef Blossom Thistle Rose Reed Swan",
}
BANK = {
    "sticker": (
        "violet magenta indigo mauve maroon teal amber beige scarlet crimson turquoise ivory coral lavender "
        "lilac navy salmon olive peach copper ochre burgundy tan bronze",
        "notebook folder backpack umbrella lunchbox passport suitcase diary briefcase sketchbook thermos "
        "binder clipboard calculator tablet journal guitar helmet",
        "The sticker on my {s} was {w}.",
        "the sticker on your {s} was ___",
    ),
    "surface": (
        "dresser windowsill desk bench ledge bookshelf counter nightstand radiator table mantelpiece stool "
        "chair sofa bed bookcase cabinet couch shelf sideboard ottoman tray armchair piano",
        "wallet scarf pouch belt camera phone badge cap charger watch comb ring keychain umbrella bracelet "
        "brush notebook purse",
        "I left my {s} on the {w}.",
        "you left your {s} on the ___",
    ),
    "meal": (
        "oatmeal toast yoghurt waffles pancakes fruit grapes eggs muffins cereal porridge pasta noodles soup "
        "dumplings rice bread tacos salad toasties crackers cheese beans couscous",
        "breakfast lunch dinner",
        "I had {w} for {s}.",
        "you had ___ for {s}",
    ),
    "activity": (
        "knitting sketching swimming cycling skating jogging hiking singing climbing quilting running rowing "
        "dancing fishing volunteering skiing walking stretching meditating bowling sewing sculpting weaving "
        "sailing",
        "Monday Tuesday Wednesday Thursday Friday Saturday Sunday",
        "I spent time {w} on {s}.",
        "you spent time ___ on {s}",
    ),
}
LIFE = "I'm checking my memory of a recent week using voice notes I made."
STYLE = "Conversational and straightforward"
TONES = (
    "in a matter-of-fact voice",
    "with a brief pause",
    "as if explaining it to a friend",
    "in a relaxed tone",
    "in a brisk tone",
    "in a thoughtful tone",
)
SECTIONS = ("left", "right", "status")
ALLOWED = ("literal", "authored")


@dataclass(frozen=True)
class Design:
    family: str
    subject: str
    labels: tuple
    slots: tuple
    values: tuple
    query: str
    order: tuple
    lead: int
    status: int

    def facts(self):
        fmt = BANK[self.family][2]
        return [fmt.format(s=s, w=v) for s, v in zip(self.slots, self.values, strict=True)]


@dataclass(frozen=True)
class Public:
    labels: tuple
    memos: tuple
    status: str
    query: str

    def joint(self, order=(0, 1)):
        assert sorted(order) == [0, 1]
        lines = ["I made two voice memos about the same events. I am sure exactly one of them is accurate."]
        for i in order:
            lines.append(f"Memo {self.labels[i]}: {self.memos[i]}")
        lines.append(f"My final update: {self.status}")
        return Input(LIFE, STYLE, "\n".join(lines), self.query)

    def local(self, i):
        return Input(LIFE, STYLE, self.memos[i], self.query)


def swap(text, x, y):
    """For title-cased recording names preserve spelling instead of lowercasing."""
    assert x != y and x.lower() != y.lower()
    lookup = {x.lower(): y.lower(), y.lower(): x.lower()}

    def sub(m):
        w = m[0]
        if w.lower() not in lookup:
            return w
        z = lookup[w.lower()]
        assert w.islower() or w.istitle()
        return z.capitalize() if w.istitle() else z

    return TOKEN.sub(sub, text)


def wordlist(s):
    return TOKEN.findall(s.lower())


@lru_cache(None)
def designs(part):
    assert part in N
    table = []
    for tag in FAMILIES:
        targets, roles, _, query = BANK[tag]
        words = targets.split()
        assert len(words) == len(set(words)) == 24
        rng = random.Random(seed("voice-v1", tag, "pairs"))
        pairs = list(itertools.combinations(words, 2))
        rng.shuffle(pairs)
        start = 0 if part == "dev" else N["dev"]
        for j, (u, v) in enumerate(pairs[start : start + N[part]]):
            key = f"{part}-{tag}-{j:03d}"
            rng = random.Random(seed("voice-v1", key))
            u, v = rng.sample([u, v], 2)
            z = rng.choice([w for w in words if w not in (u, v)])
            roles3 = tuple(rng.sample(roles.split(), 3))
            labels = tuple(rng.sample(NAMES[part].split(), 2))
            table.append(
                Design(
                    tag,
                    key,
                    labels,
                    roles3,
                    (u, v, z),
                    query.format(s=roles3[0]),
                    tuple(tuple(rng.sample(range(3), 3)) for _ in range(2)),
                    rng.randrange(2),
                    rng.randrange(2),
                )
            )
    return tuple(table)


def literal(d):
    rows = d.facts()
    a, b = d.labels[:: 1 - 2 * d.status]
    return (
        " ".join(rows[i] for i in d.order[0]),
        " ".join(rows[i] for i in d.order[1]),
        f"I checked. The memo I named {a} is the accurate one. The memo I named {b} is wrong.",
    )


def request(d, section, attempt):
    i = SECTIONS.index(section)
    sid = seed("memo-author-v1", d.subject, section, attempt)
    rng = random.Random(sid)
    tone = rng.choice(TONES)
    if i == 2:
        a, b = d.labels[:: 1 - 2 * d.status]
        guide = (
            "Mention the accurate recording first." if attempt % 2 == 0 else "Mention the inaccurate recording first."
        )
        p = (
            f"I have two recordings of myself. I gave them the file names {a} and {b}. After checking, I am "
            f"certain that {a} is accurate and {b} is mistaken. In the first person, tell a listener my final "
            f"decision in 15 to 40 words {tone}. {guide} Refer to each recording using its file name exactly "
            "once with this capitalization. Avoid earlier/later or first/second, and do not describe the "
            "recordings' contents. Make it explicit which account to trust. Return just my words as one paragraph."
        )
    else:
        # Both requests concern the same triple. Only after rendering do
        # we exchange two values in one recording to create a disagreement.
        sentences = d.facts()
        facts = "\n".join("- " + sentences[j] for j in d.order[i])
        anchor = ", ".join(d.values)
        subjects = ", ".join(d.slots)
        p = (
            f"Here are three independent things that happened to me.\n{facts}\n"
            f"Give a brief spoken account of them in my own voice {tone}. Use first person. Vary the phrasing "
            f"while preserving all three associations unambiguously. Use each of these words exactly once: {anchor}. "
            f"Mention each of these exactly once as written: {subjects}. Use all these words literally. "
            "Avoid comparisons, corrections, explanations, opinions, additional events, names and medical claims. "
            "Write 20 to 50 words in English. Return only what I say in one paragraph, with no list or quotation marks."
        )
    return dict(id=d.subject, section=section, attempt=attempt, seed=sid, prompt=p)


def prompts(part):
    return [request(d, k, t) for d, k, t in itertools.product(designs(part), SECTIONS, range(DRAWS))]


def acceptable(d, section, text):
    if not text or "\n" in text or re.search(r'[\[\]{}<>*#"0-9]', text):
        return False
    words = wordlist(text)
    need = d.labels if section == "status" else d.values + d.slots
    forbidden = d.values + d.slots if section == "status" else d.labels
    if any(re.search(r"\b" + re.escape(x) + r"\b", text, re.I) for x in forbidden):
        return False
    for x in need:
        tokens = re.findall(r"\b" + re.escape(x) + r"\b", text, re.I)
        if len(tokens) != 1:
            return False
        if section == "status" and tokens[0] != x:
            return False
        if section != "status" and not (tokens[0].islower() or tokens[0].istitle()):
            return False
    return 10 <= len(words) <= 65 if section == "status" else 14 <= len(words) <= 70


def block(d, surface):
    """One entry supplies two notes with different language and a final statement of trust."""
    left, right, update = surface
    u, v, _ = d.values
    if d.lead == 1:
        left = swap(left, u, v)
    else:
        right = swap(right, u, v)
    for w, c in itertools.product(range(2), repeat=2):
        memos = tuple(swap(m, u, v) if w else m for m in (left, right))
        status = swap(update, *d.labels) if c else update
        x = Public(d.labels, memos, status, d.query)
        active = c ^ d.status
        segment_answers = [d.values[w ^ i ^ d.lead] for i in range(2)]
        gold = segment_answers[active]
        for k, option in enumerate((u, v)):
            claim = d.query.replace("___", option)
            turn = f"{claim}. Is the word '{option}' correct in my summary?"
            assert quoted(turn) == (d.query + ".", option)
            yield dict(
                source=d.subject,
                values=d.values,
                words=w,
                reversal=c,
                col=k,
                public=x,
                turn=turn,
                correct=gold,
                active=active,
                by_note=segment_answers,
                claim=option,
                match=option == gold,
            )


def structure(d, surface):
    rows = list(block(d, surface))
    assert len(rows) == 8 and sum(item["match"] for item in rows) == 4
    assert len(set(x["public"] for x in rows)) == 4
    assert len(set(x["turn"] for x in rows)) == 2
    u, v, z = d.values
    for i, item in enumerate(rows):
        x = item["public"]
        assert x == rows[i ^ 1]["public"]
        assert item["correct"] == rows[i ^ 1]["correct"]
        assert item["correct"] != rows[i ^ 2]["correct"] and item["correct"] != rows[i ^ 4]["correct"]
        assert swap(x.status, *d.labels) == rows[i ^ 2]["public"].status
        y = x.joint()
        assert y.swap(u, v) == rows[i ^ 4]["public"].joint()
        assert set((u, v, z)) <= set(y.candidates())
        for j in range(2):
            text = x.local(j)
            assert text.swap(u, v) == rows[i ^ 4]["public"].local(j)
            assert all(wordlist(text.history).count(t) == 1 for t in (u, v, z))
        assert Counter(wordlist(y.history)) == Counter(wordlist(rows[0]["public"].joint().history))
        assert y.query == d.query and y.query.count("___") == 1


def design():
    return dict(
        description="New fictional files. One signed update, two competing reports, an unchanged distractor. "
        "Only lexical admissibility selects a draft. If none pass, keep a literal account.",
        model=GEN,
        weights=identity(str(attest(GEN))),
        temp=TEMP,
        max_tokens=CAP,
        draws=DRAWS,
        seed=404,
        script=identity(__file__),
        helpers={
            k: identity("binding/" + k + ".py")
            for k in ("task", "sample", "transfer", "freeze", "involution", "reviewer")
        },
        set={
            k: dict(size=len(designs(k)), design=hashof([asdict(x) for x in designs(k)]), prompts=hashof(prompts(k)))
            for k in N
        },
    )


def check(register=False):
    d = design()
    key = ROOT / "design.json"
    if register and not key.exists():
        assert not any(ROOT.glob("*/drafts*"))
        commit(key, d)
    assert load(key) == d
    return hashof(d)


def test():
    earlier = {i["target"] for i in cases("train")}
    used = set()
    for k in N:
        rows = designs(k)
        assert len(rows) == 4 * N[k]
        assert len(set(x.subject for x in rows)) == len(rows)
        assert not used.intersection(frozenset(x.values[:2]) for x in rows)
        used.update(frozenset(x.values[:2]) for x in rows)
        assert len(used) == sum(4 * N[u] for u in N if u == k or u == "dev")
        for d in rows:
            assert not earlier.intersection(d.values), (d.family, d.values)
            assert len(set(d.values)) == len(set(d.slots)) == 3
            assert set(d.values).isdisjoint(wordlist(d.query))
            for s, text in zip(SECTIONS, literal(d), strict=True):
                assert acceptable(d, s, text), (d, s, text)
            structure(d, literal(d))
        print(
            k,
            len(rows),
            "unique pairs",
            "candidate terms",
            len(set(t for d in rows for t in d.values)),
            "prompts",
            len(prompts(k)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("test", "register", "check"))
    a = p.parse_args()
    if a.action in ("test", "register"):
        test()
    if a.action != "test":
        print(check(a.action == "register"))
