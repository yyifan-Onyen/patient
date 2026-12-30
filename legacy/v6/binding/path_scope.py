"""A crossed correction with an unseen combination of wording and speaker.

These are distinct synthetic extensions. The main evaluation and all
original samples are untouched. A case has a single clean mapping before
the clarification. Only a speaker's own retraction changes its meaning.
"""

import itertools
from collections import Counter
from dataclasses import asdict
from functools import lru_cache

from .alternative import sequence
from .assessment import TRIALS, identity
from .freeze import commit, design, hashof, load
from .involution import Input, visible
from .path_vote import fit
from .sample import OUT
from .task import cases
from .transfer import observed
from .transpose import BATCH, CONDITIONS, SIZES, VIEW, methods, plan

ROOT = OUT / "path-study"
FORMS = ("separate", "together", "reference")
SCENES = tuple(itertools.product(FORMS, (0, 1), (0, 1)))
LEARNERS = ("frozen", "vanilla", "paired", "shuffle")
FILES = (
    "path_kernel path_vote path_scope path_reader path_result alternative relative_path route "
    "task transfer propagate rules results transpose involution witness witness_report diagnostics"
).split()


def changes(style, first, reversed_key):
    # The two lists have the same bag of words within every intervention.
    assert style in FORMS and first in (0, 1) and reversed_key in (0, 1)
    if style == "reference":
        terms = ("my neighbor's", "mine")
        good, bad = terms[1 - reversed_key], terms[reversed_key]
        clarification = "One of us gave a key backwards. The error was " + (
            f"{bad}, not {good}." if first else f"not {good}, but {bad}."
        )
    else:
        state = ("right", "backwards")
        pieces = (f"I got my key {state[reversed_key]}", f"my neighbor got their key {state[1 - reversed_key]}")
        z, w = pieces[first], pieces[1 - first]
        clarification = f"{z}. {w[0].upper()}{w[1:]}." if style == "separate" else f"{z}, whereas {w}."
        clarification = clarification[0].upper() + clarification[1:]
    return clarification + " If a key was wrong, trade the meanings of its labels. The entries are accurate."


@lru_cache(None)
def source(part):
    assert part in ("dev", "test")
    result = [r for r in cases(part) if r["level"] == 1]
    assert len(result) == (240 if part == "dev" else 960)
    assert len({r["source"] for r in result}) == len(result) // 4
    for i in range(0, len(result), 4):
        group = result[i : i + 4]
        assert [r["cell"] for r in group] == list(range(4))
        for j, r in enumerate(group):
            assert observed(r["turn"]) == (r["query"], r["claim"])
            assert r["choices"][j % 2] == r["claim"]
            assert group[j ^ 2]["target"] != r["target"]
    return result


def public(part, *scene):
    suffix = changes(*scene)
    docs = []
    for r in source(part):
        base = visible(r, "main")
        docs.append(Input(base.life, base.style, base.history + " " + suffix, base.query))
    assert docs[::2] == docs[1::2]
    return docs


def check():
    words = set()
    for form, order in itertools.product(FORMS, (0, 1)):
        a, b = [changes(form, order, z) for z in (0, 1)]
        assert Counter(sequence(a)) == Counter(sequence(b)) and a != b
        words.update(sequence(a))
    for part in ("dev", "test"):
        rows = source(part)
        for r in rows:
            assert not words.intersection(r["choices"])
        for scene in SCENES:
            docs = public(part, *scene)
            assert len(docs) == len(rows)
            for i, (d, r) in enumerate(zip(docs, rows, strict=True)):
                assert d.swap(*r["choices"]) == docs[i ^ 2]
                assert all(sequence(d.history).count(w) == 1 for w in r["choices"])
    return len(SCENES)


def study():
    assert check() == 12
    surveys = {f"{b}-{t}": fit(b, t)[1] for b, t in itertools.product(SIZES, TRIALS)}
    assert len({hashof(a["decoder"]) for a in surveys.values()}) == 1
    return dict(
        parent=hashof(design()),
        inputs=hashof(plan()),
        code={k: identity("binding/" + k + ".py") for k in FILES},
        surveys=surveys,
        sets={
            part: hashof([asdict(visible(r, "main")) | dict(claim=observed(r["turn"])[1]) for r in source(part)])
            for part in ("dev", "test")
        },
        orders=[changes(*scene) for scene in SCENES],
        models={str(b): dict(zip(LEARNERS, methods(b)[:4], strict=True)) for b in SIZES},
        sizes=list(SIZES),
        base_conditions=list(CONDITIONS),
        original="four-form fallback to verified frozen reader",
        speaker="all four cells, both owners and both clause orders, per style",
        comparison="chapter uses synthetic data only and one development-motivated seed for the neural probes",
        batch=BATCH,
        view=VIEW,
    )


def register():
    path = ROOT / "study.json"
    if not path.exists():
        assert not any((ROOT / "test").rglob("*.json"))
    obj = study()
    commit(path, obj)
    print("Path study", hashof(obj))


@lru_cache(None)
def validated():
    obj = load(ROOT / "study.json")
    assert hashof(study()) == hashof(obj)
    return obj


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["check"]:
        print("Treatment families", check())
    else:
        assert sys.argv[1:] == ["register"]
        register()
