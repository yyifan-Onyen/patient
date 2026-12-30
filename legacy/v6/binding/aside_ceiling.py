"""A deliberately task-specific parser used only as an upper reference.

The statistical readers have no access to the templates or this module.
Only the unordered public lists, actual two strings and queries enter here.
"""

from .aside import PERMS, Reading, old

TAGS = (("star", "heart"), ("yellow", "pink"), ("indoors", "outdoors"), ("brother", "cousin"))


def decode(x: Reading, note):
    roles = [v.lower() for v in x.roles]
    words = x.words
    history = []
    lone = {}
    for chunk in note.split("."):
        tokens = old.wordlist(chunk)
        subjects = [v for v in tokens if v in roles]
        objects = [v for v in tokens if v in words]
        if len(subjects) == len(objects) == 1:
            lone[subjects[0]] = objects[0]
        else:
            history.extend(tokens)
    assert len(lone) == 1
    a, b = [w for w in history if w in roles]
    u, v = [w for w in history if w in words]
    if "former" in history:
        inversion = history.index("former") > history.index("latter")
    elif "skip" in history or "leaving" in history:
        index = history.index("skip" if "skip" in history else "leaving")
        inversion = next(t for t in history[index:] if t in roles) == a
    elif "order" in history:
        inversion = "reverse" in history
    else:
        (tag_pair,) = [p for p in TAGS if set(p) <= set(history)]
        tag_seq = [w for w in history if w in tag_pair]
        assert len(tag_seq) == 4
        inversion = tag_seq[0] != tag_seq[2]
    lone[a], lone[b] = (v, u) if inversion else (u, v)
    return tuple(words.index(lone[s]) for s in roles)


def solve(x: Reading):
    return tuple(decode(x, n) for n in x.notes)


def truth(item, perm):
    original = tuple(item.visible.words.index(k) for k in item.visible.canonical())
    assert original in PERMS and perm in PERMS
    return tuple(tuple(perm[original.index(i)] for i in t) for t in item.target)


def check(designs):
    count = 0
    for r in designs:
        for i in r.versions:
            assert solve(i.visible) == i.target
            for p in PERMS:
                assert solve(i.visible.realize(p)) == truth(i, p)
                count += 1
    print("Exact template upper reference", count)
    return count
