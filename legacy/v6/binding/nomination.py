"""Post hoc analysis of reciprocal proposals and a fixed refusal rule.

The principal question is whether the requested correction is still
available. All screening here uses only one claim and one history. Gold
words enter the classifier of failure modes only after nomination.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from . import alternative as alt
from . import realign as study
from . import screen_study as screen
from .assessment import identity
from .freeze import commit, hashof, load
from .involution import Input
from .results import material

OUT = study.ROOT / "quality"
LIMIT = 0.75
RULES = ("always", "near", "sides", "never")
KINDS = ("discard", "unavailable", "paired", "mixed")
DESIGN = OUT / "definition.json"


@dataclass(frozen=True)
class Decision:
    words: tuple
    weight: float
    left: bool
    right: bool

    def use(self, rule):
        assert rule in RULES
        if not self.words or rule == "never":
            return False
        if rule == "always":
            return True
        if rule == "near":
            return self.weight >= LIMIT
        return self.left and self.right


@lru_cache(maxsize=65536)
def decide(doc, x):
    pair = alt.propose(doc, x)
    if not pair.mutual:
        return Decision((), 0.0, False, False)
    assert len(pair.pair) == 2 and x in pair.pair
    a, b = pair.pair
    assert alt.propose(doc, a) == alt.propose(doc, b)
    tok = alt.sequence(doc.history)
    u, v = alt.context(tok, a, b)
    return Decision(tuple(pair.pair), float(pair.quality), bool(u[0][0]), bool(v[0][0]))


def category(options, truth, rule):
    chosen = [d.words if d.use(rule) else () for d in options]
    assert len(chosen) == len(truth) == 4
    if not any(chosen):
        return "discard"
    if any(q and correct not in q for q, correct in zip(chosen, truth, strict=True)):
        return "unavailable"
    true = set(truth)
    if all(set(x) == true for x in chosen):
        return "paired"
    return "mixed"


def kinds(docs, claims, truth):
    assert len(set(truth)) == 2 and truth[0] == truth[1] and truth[2] == truth[3]
    assert set(claims[:2]) == set(claims[2:]) == set(truth)
    assert docs[0] == docs[1] and docs[2] == docs[3]
    options = [decide(h, c) for h, c in zip(docs, claims, strict=True)]
    for i, z in enumerate(options):
        if z.words and truth[i] not in z.words:
            assert truth[i] != claims[i]
            # Any reader restricted to the nominated pair fails on
            # this false statement, independent of its word ranking.
    return {r: category(options, truth, r) for r in RULES}


def standard(part, condition):
    docs, claims = study.records(part, condition)
    rows = material(part, condition)
    assert len(rows) == len(docs) and len(rows) % 4 == 0
    for start in range(0, len(rows), 4):
        block = slice(start, start + 4)
        gt = [v["target"] for v in rows[block]]
        assert len({v["group"] for v in rows[block]}) == 1
        assert all(v["claim"] == c for v, c in zip(rows[block], claims[block], strict=True))
        yield rows[start]["source"], rows[start]["group"], kinds(docs[block], claims[block], gt)


def drafts(part):
    rows = screen.data(part)
    for (r, a), (s, b) in zip(rows[::2], rows[1::2], strict=True):
        assert r["draw"] == s["draw"] and r["id"] == s["id"]
        assert set(r["choices"]) == set(s["choices"]) == {r["target"], s["target"]}
        facts = [r["target"]] * 2 + [s["target"]] * 2
        yield r["id"], r["draw"], kinds([a, a, b, b], list(r["choices"]) * 2, facts)


def inventory(part):
    result = {}
    for c in (*study.CONDITIONS, "drafts"):
        entries = list(drafts(part) if c == "drafts" else standard(part, c))
        assert len({(s, i) for s, i, _ in entries}) == len(entries)
        coverage = {}
        for rule in RULES:
            group = Counter(row[rule] for _, _, row in entries)
            assert set(group) <= set(KINDS)
            coverage[rule] = dict(
                n=len(entries), counts={k: group[k] for k in KINDS}, ceiling=1 - group["unavailable"] / len(entries)
            )
        assert coverage["never"]["counts"]["discard"] == len(entries)
        result[c] = dict(columns=hashof(entries), by_gate=coverage)
    return result


def setup(write=False):
    cfg = dict(
        code=identity(__file__),
        base=hashof(study.definition()),
        drafts=screen.locked(),
        inputs=study.CONDITIONS,
        gates=RULES,
        types=KINDS,
        cutoff=LIMIT,
        known="Exploratory. The four test conditions, model results and counts of recovered pairs "
        "were known. All frozen reader regressions in the prose comparison came from designs "
        "lacking complete recovery. Counts of all drafts and selected ones were known.",
        question="Count any false claim whose target is absent from an accepted pair as unsolvable. "
        "Do not attribute every other error to the reader. Retain every profile.",
        rules="Always uses reciprocal matching as originally tested. Near requires a context "
        "score of at least 3/4, the weight of one immediate lexical match. "
        "Sides requires an immediate match on both sides, including punctuation. "
        "Never always uses the two guesses. Use only the public history and proposal.",
        validation="Report the four conditions, every structurally acceptable draft and the eligible "
        "but unselected drafts. The same source profiles and some texts recur. "
        "No new confirmatory or generalization claim.",
    )
    if write:
        commit(DESIGN, cfg)
    assert hashof(load(DESIGN)) == hashof(cfg)
    return hashof(cfg)


def run(part):
    plan = setup()
    info = inventory(part)
    commit(OUT / (part + ".json"), dict(plan=plan, part=part, results=info))
    for name, obj in info.items():
        for key, v in obj["by_gate"].items():
            if key != "never":
                print(part, name, key, v["n"], *[v["counts"][x] for x in KINDS], round(100 * v["ceiling"], 2))
    print(hashof(info))


def check():
    doc = Input(
        "",
        "",
        "For the first record I wrote coal down. For the next record I wrote wax down.",
        "My first record said ___.",
    )
    assert decide(doc, "coal") == decide(doc, "wax")
    assert set(decide(doc, "coal").words) == {"coal", "wax"}
    assert decide(doc, "wax").use("sides")
    none = Decision((), 0.0, False, False)
    x = Decision(("a", "b"), 0.75, False, True)
    z = Decision(("a", "c"), 0.74, True, False)
    y = Decision(("c", "b"), 0.95, True, True)
    assert x.use("near") and not z.use("near")
    assert not x.use("sides") and y.use("sides")
    assigned = ("a", "a", "b", "b")
    n = 0
    for options in product((none, x, y, z), repeat=4):
        for rule in RULES:
            chosen = [q.words if q.use(rule) else ("a", "b", "c") for q in options]
            possible = any(attempt == assigned for attempt in product(*chosen))
            assert possible == (category(options, assigned, rule) != "unavailable")
            n += 1
    print(n, "logical feasibility checks passed")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=("check", "register", "verify", "dev", "test"))
    v = a.parse_args().action
    if v == "check":
        check()
    elif v in ("register", "verify"):
        print(setup(v == "register"))
    else:
        run(v)
