"""Three quoted entries and six public rearrangements, separate from the core study."""

import argparse
import itertools
import math
import random
import re
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from . import correction_graph as cg
from . import freeze, involution, task
from .assessment import identity, weights
from .sample import OUT, seed

ROOT = OUT / "three-values"
QUOTED = re.compile(r'"([a-z]+)"')
BATCH = 32
SIZES = (4, 8)
PARTS = ("dev", "test")
READERS = ("frozen", "vanilla")
TITLES = ("the number of lock checks", "who checked each item", "the order of my tasks", "what I wanted to check")
KEYS = (
    ("before breakfast", "at noon", "after dinner"),
    ("me", "my friend", "my cousin"),
    ("first", "second", "last"),
    ("the poster", "the ticket", "the receipt"),
)


@dataclass(frozen=True)
class Family:
    question: involution.Input
    target: int
    relation: int
    level: int
    source: str


def families(part):
    assert part in PARTS
    cards = task.cards(part)
    assert len(cards) == {"dev": 60, "test": 240}[part]
    for i, card in enumerate(cards):
        for relation, slots in enumerate(KEYS):
            rng = random.Random(seed("three-values", part, i, relation))
            words = sorted(rng.sample(task.CORPUS[part][relation].split(), 3))
            # The quoted spans mark alternatives without identifying a target.
            target = rng.randrange(3)
            order = rng.sample(range(3), 3)
            key_order = rng.sample(range(3), 3)
            level = (i + relation) % 3
            tags = rng.sample(task.TAGS[1 if part == "dev" else 2], 3)
            links = dict(zip(tags, slots, strict=True))
            presented = links.copy()
            x, y = rng.sample(tags, 2)
            if level == 2:
                presented[x], presented[y] = presented[y], presented[x]
            labels = slots if not level else tags
            entries = [f'{labels[o]} = "{w}"' for o, w in zip(order, words, strict=True)]
            record = f"My notes about {TITLES[relation]} list these entries. " + "; ".join(entries) + "."
            if level:
                detail = " ".join(f"{tags[k].capitalize()} stands for {presented[tags[k]]}." for k in key_order)
                record += " My key is as follows. " + detail
                if level == 2:
                    record += (
                        f" I made a mistake in that key. Swap the meanings of {x} and {y}."
                        " Leave the entries as written."
                    )
            slot = slots[order[target]]
            actor = "you" if slot == "me" else slot.replace("my ", "your ")
            query = (
                f"you checked the lock ___ times {slot}",
                f"{actor} checked the ___",
                f"you did the ___ {slot}",
                f"you looked at {slot} for the ___",
            )[relation]
            q = involution.Input(card["profile"]["life"], card["style"], record, query)
            assert slot in query or relation == 1
            assert all(w in q.candidates() for w in words)
            yield Family(q, target, relation, level, card["patient_id"])


def variants(query):
    words = QUOTED.findall(query.history)
    assert len(set(words)) == len(words) == 3
    lexicon = sorted(words)
    docs = []
    for perm in cg.PERMS:
        it = iter(perm)
        body = QUOTED.sub(lambda m, it=it: '"' + lexicon[next(it)] + '"', query.history)
        docs.append(replace(query, history=body))
    return docs


def check(families_):
    """Decode all annotations from the rendered, public text with a separate parser."""
    counts = np.zeros((4, 3), dtype=int)
    for f in families_:
        counts[f.relation, f.level] += 1
        q = f.question
        cases = variants(q)
        assert len(set(cases)) == 6
        expected = KEYS[f.relation]
        wanted = next((s for s in expected if s in q.query), None)
        if f.relation == 1:
            wanted = "me" if q.query.startswith("you ") else q.query.partition(" checked")[0].replace("your ", "my ")
        assert wanted in expected
        keys = dict(re.findall(r"([A-Za-z]+) stands for ([a-z ]+)\.", q.history.lower()))
        swap = re.search(r"Swap the meanings of ([a-z]+) and ([a-z]+)", q.history)
        if swap:
            a, b = swap.groups()
            keys[a], keys[b] = keys[b], keys[a]
        assert bool(keys) == bool(f.level) and bool(swap) == (f.level == 2)
        for u, r in enumerate(cases):
            p = r.history.split("entries. ", 1)[1].split(".", 1)[0].split("; ")
            labels = [s.partition(" = ")[0] for s in p]
            slots = [keys.get(tag, tag) for tag in labels]
            assert set(slots) == set(expected) and slots.index(wanted) == f.target
            assert variants(r) == cases
            content = QUOTED.findall(r.history)
            for i, j in itertools.combinations(range(3), 2):
                v = cg.swap(u, i, j)
                assert r.swap(content[i], content[j]) == cases[v]
    assert counts.min() == counts.max()
    print("Validated source and swap structure", counts.tolist())


def label(b, arm):
    assert arm in READERS
    return f"frozen-{b}" if arm == "frozen" else f"recall-{b}-vanilla-27"


def design():
    return dict(
        primary=freeze.hashof(freeze.design()),
        code={
            k: identity(f"binding/{k}.py")
            for k in ("correction_graph", "cycle_reader", "involution", "task", "sample", "cycle_result")
        },
        sizes=list(SIZES),
        models=list(READERS),
        mix=cg.MIX,
        policies=list(cg.POLICIES),
        conditions={s: freeze.hashof([asdict(f) for f in families(s)]) for s in PARTS},
        training="none",
        n=3,
        input="publicly quoted alternatives, missing-word prompt only",
        comparison="project vs read",
        resampling="10000 draws at source, all permutations and relations together",
        precision="bfloat16 model, double-precision matrix",
        batch=BATCH,
    )


def register():
    study = design()
    first = freeze.load(ROOT / "study.json")
    stamp = freeze.hashof(first)
    assert stamp == "d44416ade3fde262e72091f203d06b42d417947f1181b519169d9b669129aae4"
    assert first["code"]["cycle_reader"] == identity(str(ROOT / "reader-v1.py"))
    updated = first | {"code": first["code"] | {"cycle_reader": identity(__file__)}}
    assert study == updated
    study["prior"] = stamp
    study["repair"] = "remove duplicate argument from prefix lookup iterator, before recording any scores"
    freeze.commit(ROOT / "study2.json", study)
    print("Three values", freeze.hashof(study), flush=True)
    return study


def logps(reader, questions):
    """Score all three complete words. Reuse logits for shared subtoken histories."""
    tokens = []
    for doc in questions:
        ids, space = involution.prompt(reader.tok, doc, "word")
        terms = QUOTED.findall(doc.history)
        assert len(terms) == 3
        tokens.append((ids, [reader.encode(w, space) for w in terms]))
    answer = np.zeros((len(tokens), 3), dtype=np.float64)
    longest = max(len(a) for _, v in tokens for a in v)
    for depth in range(longest):
        groups = {}
        for row, (_, targets) in enumerate(tokens):
            for col, word in enumerate(targets):
                if len(word) > depth:
                    groups.setdefault((row, word[:depth]), []).append((col, word[depth]))
        inputs = [tokens[row][0] + list(prefix) for row, prefix in groups]
        wanted = [sorted({t for _, t in members}) for members in groups.values()]
        output = reader.logps(inputs, wanted)
        for ((row, _), members), preds in zip(groups.items(), output, strict=True):
            for col, token in members:
                answer[row, col] += preds[token]
    assert np.isfinite(answer).all() and np.all(answer <= 0.0)
    return answer


def destination(b, arm, part):
    return ROOT / part / (label(b, arm) + ".json")


def run(b, parts):
    study = register()
    lock = freeze.validate(b, "core")
    freeze.attest(str(b))
    reader = None
    for arm in READERS:
        model = label(b, arm)
        assert weights(model) == lock["weights"][model]
        for part in parts:
            path = destination(b, arm, part)
            spec = dict(design=freeze.hashof(study), reader=model, weights=weights(model), data=part)
            if path.exists():
                assert spec == freeze.load(path)["signature"]
                continue
            docs = [x for f in families(part) for x in variants(f.question)]
            if not reader:
                reader = involution.Reader(b, batch=BATCH)
            if reader.label != model:
                reader.set_weights(model)
            assert reader.label == model
            reader.cost.clear()
            start = time.monotonic()
            score = logps(reader, docs)
            seconds = time.monotonic() - start
            cost = dict(reader.cost)
            # Exhaustive three-word scores must match the old independent
            # implementation on both of its selected words for a small block.
            reader.cost.clear()
            count = min(48, len(docs))
            reference = involution.best_two(
                reader, docs[:count], "word", pairs=[QUOTED.findall(d.history) for d in docs[:count]], all_words=True
            )
            for doc, row, (_, best) in zip(docs[:count], score[:count], reference, strict=True):
                for w, v in zip(QUOTED.findall(doc.history), row, strict=True):
                    if w in best:
                        assert math.isclose(v, best[w], rel_tol=0, abs_tol=1e-6)
            data = dict(
                signature=spec,
                values=score.reshape(-1, 6, 3).tolist(),
                elapsed=seconds,
                count=len(docs),
                hardware=reader.placement,
                cost=cost,
                checked=2 * count,
                check_cost=dict(reader.cost),
            )
            freeze.commit(path, data)
            print("Scored", part, model, len(docs), round(seconds, 2), cost, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("check", "register", "run"))
    cli.add_argument("--size", type=int, choices=SIZES)
    cli.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    a = cli.parse_args()
    if a.action == "check":
        cg.exercise()
        for split in PARTS:
            check(families(split))
    elif a.action == "register":
        register()
    else:
        run(a.size, a.parts)
