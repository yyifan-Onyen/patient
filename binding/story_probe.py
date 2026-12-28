"""Diagnostic prompt study after reading the 4B external results.

In a separate contrast apply only a pronoun mask at decoding, then ask
explicitly about the pronoun, keeping the same filtered vocabulary. Only
the public sentence is available to either reader.
"""

import argparse
import re
from collections import Counter
from dataclasses import dataclass

from . import freeze, involution, story, story_eval, transpose, witness
from .assessment import identity

HERE = story_eval.DEST / "controlled"
MODES = ("block", "ask")
ARMS = ("frozen", "vanilla")
OLD = "in your quote the word in brackets refers to ___"


def pronoun(text):
    x = re.findall(r"\[([a-z]+)\]", text)
    assert len(x) == 1
    return x[0]


@dataclass(frozen=True)
class Quote(involution.Input):
    def candidates(self):
        standard = involution.Input(self.life, self.style, self.history, OLD)
        focus = pronoun(self.history)
        return [s for s in standard.candidates() if s != focus]


def create(doc, mode):
    assert type(doc) is involution.Input and doc.query == OLD
    p = pronoun(doc.history)
    q = OLD if mode == "block" else f"by the pronoun '{p}' in this sentence you meant the person or thing named ___"
    return Quote(doc.life, doc.style, doc.history, q)


def design():
    sample = story.open_docs(story.corpus())
    for h in sample:
        a, b = (create(h, k) for k in MODES)
        assert a.candidates() == b.candidates()
        assert set(a.candidates()) == set(h.candidates()) - {pronoun(h.history)}
    for e in story.corpus():
        if e.status == "reversible":
            for mode in MODES:
                a, b = (create(t.account, mode) for t in e.turns)
                first, second = [x.split()[-1] for x in e.turns[0].options]
                assert a.swap(first, second) == b and b.swap(first, second) == a
    prior = story_eval.DEST / "summary-4.json"
    previous = freeze.load(prior)
    assert previous["plan"] == freeze.hashof(story_eval.procedure())
    return dict(
        code=identity(__file__),
        parent=previous["plan"],
        inspected=identity(str(prior)),
        modes=list(MODES),
        checkpoint={str(b): [witness.label(b, a) for a in ARMS] for b in (4, 8)},
        motivation="Pronoun emitted on 140/212 inputs at 4B frozen. Prespecified before 8B or alternate prompts.",
        metric="both correct among 106 casefolded exact pairs, plus pronoun-copy counts in the original data",
        role="diagnostic only",
    )


def register():
    spec = design()
    freeze.commit(HERE / "protocol.json", spec)
    print("Story controls", freeze.hashof(spec), flush=True)
    return spec


def run(b):
    spec = register()
    names = spec["checkpoint"][str(b)]
    locked = transpose.eligible(b, "test", names)
    original = story.open_docs(story.corpus())
    engine = None
    for label in names:
        for mode in MODES:
            path = HERE / f"{label}-{mode}.json"
            meta = dict(study=freeze.hashof(spec), reader=label, prompt=mode, weights=locked[label])
            if path.is_file():
                assert freeze.load(path)["meta"] == meta
                continue
            docs = [create(h, mode) for h in original]
            if engine is None:
                engine = involution.Reader(b, batch=transpose.BATCH)
            if engine.label != label:
                engine.set_weights(label)
            data = story_eval.opened(engine, docs)
            result = dict(meta=meta, answers=data, placement=engine.placement)
            freeze.commit(path, result)
            print(b, label, mode, len(docs), freeze.hashof(result), flush=True)


def report(b):
    spec = register()
    names = spec["checkpoint"][str(b)]
    locked = transpose.eligible(b, "test", names)
    data = [e for e in story.corpus() if e.status == "reversible"]
    docs = story.open_docs(data)
    targets = [z.options[y].split()[-1] for e in data for z, y in zip(e.turns, e.correct, strict=True)]
    output = {}
    for label in names:
        results = {}
        primary = freeze.load(story_eval.DEST / f"{label}.json")
        assert primary["identity"]["study"] == spec["parent"]
        for mode in ("original", *MODES):
            if mode == "original":
                answers = primary["open"]
            else:
                obj = freeze.load(HERE / f"{label}-{mode}.json")
                assert obj["meta"] == dict(study=freeze.hashof(spec), reader=label, prompt=mode, weights=locked[label])
                answers = obj["answers"]
            y = answers["predictions"]
            copies = sum(x["plain"] == pronoun(h.history) for x, h in zip(y, docs, strict=True))
            if mode != "original":
                assert not copies
            cols = {}
            summary = {}
            for method in story_eval.OPEN:
                correct = [int(x[method] == t) for x, t in zip(y, targets, strict=True)]
                cols[method] = [int(a and b) for a, b in zip(correct[::2], correct[1::2], strict=True)]
                diff = Counter(a - b for a, b in zip(cols[method], cols["plain"], strict=True))
                summary[method] = [sum(correct), sum(cols[method]), diff[1], diff[-1]]
            assert summary["checked"][-1] == 0
            if mode == "original" and label == "frozen-4":
                assert copies == 140
            results[mode] = dict(pronoun=copies, totals=summary, n=len(data), answers=freeze.hashof(answers))
            print(label, mode, copies, *summary.values())
        output[label] = results
    freeze.commit(HERE / f"summary-{b}.json", dict(study=freeze.hashof(spec), results=output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register", "run", "report"))
    p.add_argument("size", type=int, nargs="?", choices=(4, 8))
    a = p.parse_args()
    if a.phase == "register":
        register()
    elif a.phase == "run":
        run(a.size)
    else:
        report(a.size)
