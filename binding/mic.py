"""A matched test of the equal-count assumption.

A microphone check is unrelated to the requested experience. In one
condition a rehearsal word is also a detail of the record. Account-wide
replacement of a word no longer preserves its unrelated occurrence.
"""

import argparse
import itertools
import random
import re
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache

from .assessment import identity
from .freeze import commit, hashof, load
from .involution import TOKEN, Reader, read, visible
from .protect_turn import counts
from .realign import additional, definition, requests
from .sample import OUT, seed
from .task import CORPUS, cases
from .transfer import observed
from .transpose import BATCH, SIZES, VIEW, eligible

ROOT = OUT / "microphone"
REHEARSAL = "For a microphone test I read '{a}' and '{b}' aloud. That exercise was unrelated to my account."
WARMUP = re.compile(re.escape(REHEARSAL).replace(r"\{a\}", "[a-z]+").replace(r"\{b\}", "[a-z]+"))
CONDITIONS = ("neither", "both", "one")
PARTS = ("dev", "test")
TRIAL = 27


def arm(b):
    return (f"frozen-{b}", f"recall-{b}-vanilla-{TRIAL}")


def select(part):
    """One episode per source, balancing relation and realization jointly."""
    rows = cases(part)
    sample = []
    n = len(rows) // 16
    for i in range(n):
        block = i // 16
        order = list(range(4))
        random.Random(seed("mic-order", part, block)).shuffle(order)
        k = 16 * i + 4 * order[(i % 16) // 4]
        sample.extend(rows[k : k + 4])
    assert len({row["source"] for row in sample}) == len(sample) // 4 == n
    tally = Counter((r["rel"], r["level"]) for r in sample[::4])
    assert len(tally) == 16 and max(tally.values()) - min(tally.values()) <= 1
    return sample


def clean(text):
    return WARMUP.sub("", text).strip()


def rehearsal(row, part, i, c):
    """The perturbation writer may see proposed words. Their truth is unused."""
    g = random.Random(seed("mic-choice", part, i))
    history = row["history"]
    choices = sorted(row["choices"])
    pool = sorted({*CORPUS[part][row["rel"]].split()} - set(counts(history)) - set(choices))
    a, b = g.sample(pool, 2)
    x, y = g.sample(choices, 2)
    if c == "both":
        first = sorted((x, y), key=lambda s: list(w.lower() for w in TOKEN.findall(history)).index(s))
        a, b = first
    elif c == "one":
        a = x
    else:
        assert c == "neither"
    if g.randrange(2):
        a, b = b, a
    intro = REHEARSAL.format(a=a, b=b)
    before = seed("mic-side", part, i // 2) % 2 == i % 2
    result = f"{intro} {history}" if before else f"{history} {intro}"
    assert clean(result) == history
    return result


@lru_cache(6)
def make(part, c):
    rows = select(part)
    pairs = []
    speakers = []
    proposals = []
    assert part in PARTS and c in CONDITIONS
    for i, r in enumerate(rows):
        h = replace(visible(r, "main"), history=rehearsal(r, part, i // 4, c))
        x = observed(r["turn"])[1]
        assert x in h.candidates()
        speakers.append(h)
        proposals.append(x)
        if i % 4 == 3:
            a, a1, b, b1 = speakers[-4:]
            x, y = proposals[-2:]
            assert a == a1 and b == b1
            assert counts(a.history) == counts(b.history)
            assert (a.swap(x, y) == b) == (c != "one")
            observed_counts = sorted(counts(a.history)[w] for w in (x, y))
            assert observed_counts == {"neither": [1, 1], "both": [2, 2], "one": [1, 2]}[c]
            pairs.append((a, b))
    assert len(pairs) * 4 == len(speakers)
    return rows, speakers, proposals


def fingerprint(part, c):
    rows, speakers, proposals = make(part, c)
    return hashof(dict(inputs=[asdict(s) for s in speakers], words=proposals, source=[r["group"] for r in rows]))


def design():
    stamp = {
        "parent": hashof(definition()),
        "episode": REHEARSAL,
        "source": {f: identity(f"binding/{f}.py") for f in ("mic", "mic_report", "protect_turn", "realign")},
        "inputs": {f"{p}-{c}": fingerprint(p, c) for p, c in itertools.product(PARTS, CONDITIONS)},
        "experiments": {str(b): arm(b) for b in SIZES},
    }
    commit(ROOT / "design.json", stamp)
    return hashof(stamp)


def dest(part, name, c):
    return ROOT / part / name / f"{c}.json"


def run(part, b):
    record = design()
    import torch

    names = arm(b)
    selected = eligible(b, part, names)
    engine = None
    for name in names:
        for c in CONDITIONS:
            rows, speakers, proposals = make(part, c)
            tag = dict(
                part=part,
                b=b,
                name=name,
                condition=c,
                payload=fingerprint(part, c),
                design=record,
                model=selected[name],
            )
            path = dest(part, name, c)
            if path.is_file():
                assert load(path)["tag"] == tag
                continue
            if engine is None:
                engine = Reader(b, batch=BATCH)
            if engine.label != name:
                engine.set_weights(name)
            panel = read(engine, speakers[::2], VIEW)
            req, indices = requests(panel, speakers, proposals)
            missing, cost = additional(engine, req)
            peak = torch.cuda.max_memory_allocated() / 2**30
            commit(
                path,
                dict(
                    tag=tag,
                    main=panel,
                    extra=missing,
                    cost=cost,
                    indices=indices,
                    device=engine.placement,
                    peak_gib=peak,
                ),
            )
            sec = sum(panel[u]["seconds"] for u in ("actual", "alternate")) + cost["seconds"]
            print(part, name, c, len(rows) // 4, len(req), "seconds", round(sec, 1), "GB", round(peak, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("check", "register", *PARTS))
    p.add_argument("b", type=int, nargs="?", choices=SIZES)
    z = p.parse_args()
    if z.part == "check":
        for part, c in itertools.product(PARTS, CONDITIONS):
            print(part, c, len(make(part, c)[0]) // 4, fingerprint(part, c))
    elif z.part == "register":
        assert not (ROOT / "test").exists()
        print("Microphone", design())
    else:
        assert (ROOT / "design.json").is_file()
        run(z.part, z.b)
