"""Mix support for a word across two readers and their own exchanges.

All arguments are outputs of single-history inference. Candidate scores are
prefix log probabilities. Two prefixes need not be disjoint events, so their
sum is an affinity, not a calibrated probability of a semantic outcome.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from math import exp, fsum, isfinite, log, log1p
from random import Random

WIDTH = 1e-10


@dataclass(frozen=True)
class Proposal:
    words: tuple[str, str]
    score: tuple[float, float]

    @classmethod
    def from_record(cls, row):
        a, b = row["words"]
        return cls((a, b), (row["observed"][a], row["observed"][b]))

    def __post_init__(self):
        assert len(set(self.words)) == len(self.score) == 2
        assert all(isfinite(v) and v <= 0 for v in self.score)


def direct(proposal):
    return dict(zip(proposal.words, map(exp, proposal.score), strict=True))


def mass(proposal, alternate):
    """Weight for each orientation, putting the other word in the second answer."""
    x, y = proposal.words
    assert all(isfinite(alternate[a]) and alternate[a] <= 0 for a in (x, y))
    return {x: exp(proposal.score[0] + alternate[y]), y: exp(proposal.score[1] + alternate[x])}


def mixture(terms):
    out = defaultdict(list)
    for measure in terms:
        for word, score in measure.items():
            assert score >= 0 and isfinite(score)
            out[word].append(score)
    return {w: fsum(vals) for w, vals in out.items()}


def winner(candidates, support):
    # Deterministic ties use order of mention, even for a disjoint proposal.
    options = [v for v in candidates if v in support]
    assert len(options) == len(support) > 0
    return max(options, key=support.__getitem__)


def sufficient(first, observed):
    """Unobserved counterfactual prefix likelihoods may independently range from zero to one.

    Return a uniquely optimal output when all remaining choices imply it.
    The numerical margin is conservative and can only trigger extra work.
    """
    best = max(first, key=first.__getitem__)
    upper = mixture((first, direct(observed)))
    if first[best] > max(x for name, x in upper.items() if name != best) + WIDTH:
        return best
    return None


def adaptive(candidates, proposals, query, order="confidence"):
    assert len(proposals) == 2 and order in ("confidence", "trained", "base")
    a = (int(order == "trained") if order != "confidence" else
         int(max(proposals[0].score) < max(proposals[1].score)))
    b = 1-a
    initial = mass(proposals[a], query(a))
    certain = sufficient(initial, proposals[b])
    if certain is not None:
        return certain, (a,)
    both = mixture((initial, mass(proposals[b], query(b))))
    return winner(candidates, both), (a, b)


def logits(p, other):
    x, y = p.words
    diff = fsum((p.score[0], -p.score[1], other[y], -other[x]))
    return {x: diff, y: -diff}


def pooled(candidates, margins):
    """Sum the pair-normalized scores, resolving the symmetric tail exactly.

    For a common word with signed margins u <= v, the strongest other word
    has normalized score sigma(-u). It beats sigma(u)+sigma(v) when
    2 exp(u+v) + exp(u) < 1. No subtraction of saturated sigmoids.
    """
    a, b = margins
    common = set(a).intersection(b)
    if not common:
        # A strictly increasing sigmoid preserves order across disjoint pairs.
        return winner(candidates, a | b)
    if len(common) == 2:
        # sigma(u)+sigma(v) >= 1 iff u+v >= 0.
        return winner(candidates, {k: fsum((a[k], b[k])) for k in common})
    shared, = common
    other = (a | b).copy()
    del other[shared]
    challenger = winner(candidates, other)
    u, v = sorted((a[shared], b[shared]))
    z = v + log(2)
    # Sign of log(exp(u)*(1+2*exp(v))).
    gap = fsum((u, max(z, 0.0), log1p(exp(-abs(z)))))
    return winner(candidates, {shared: gap, challenger: 0.0})


def read(candidates, rows):
    pred = tuple(Proposal.from_record(row) for row in rows)
    used = {}

    def query(i):
        return rows[i]["intervention"]

    weights = [mass(p, query(i)) for i, p in enumerate(pred)]
    complete = winner(candidates, mixture(weights))
    for order in ("confidence", "base", "trained"):
        calls = []

        def logged(i, calls=calls):
            calls.append(i)
            return query(i)

        value, requested = adaptive(candidates, pred, logged, order)
        assert value == complete and calls == list(requested)
        used[order] = requested
    regular = winner(candidates, mixture(map(direct, pred)))
    # Divide each model's scores by their sum only for this ablation.
    normalized = pooled(candidates, [logits(p, query(i)) for i, p in enumerate(pred)])
    return dict(mixture=complete, direct=regular, normalized=normalized), used


def tests():
    import itertools

    letters = tuple("abcd")
    rng = Random(408)
    n = 0
    for p, q in itertools.product(itertools.combinations(letters, 2), repeat=2):
        for _ in range(100):
            start = [Proposal(e, tuple(-rng.random()*20 for _ in range(2))) for e in (p, q)]
            changes = [{w: -rng.random()*20 for w in a.words} for a in start]
            terms = [mass(s, a) for s, a in zip(start, changes, strict=True)]
            full = winner(letters, mixture(terms))
            margins = [logits(p0, a0) for p0, a0 in zip(start, changes, strict=True)]
            normalized = pooled(letters, margins)
            # High precision is needed when two strong readers disagree.
            import decimal
            with decimal.localcontext() as context:
                context.prec = 72
                z = decimal.Decimal
                scores = {e: sum(1 / (1 + z(-s[e]).exp()) for s in margins if e in s) for e in set(p+q)}
                assert normalized == winner(letters, scores)
                assert normalized == pooled(letters, margins[::-1])
            for order in ("confidence", "base", "trained"):
                output, calls = adaptive(letters, start, changes.__getitem__, order)
                assert output == full
                if len(calls) == 1:
                    i, = calls
                    first, other = terms[i], start[1-i]
                    for extreme in itertools.product((0, 1), repeat=2):
                        last = {w: t*x for (w, t), x in zip(direct(other).items(), extreme, strict=True)}
                        assert winner(letters, mixture((first, last))) == full
                n += 1
    for p, order in itertools.product(itertools.combinations(letters, 2), permutations((0, 1))):
        props = [Proposal(p, (0.0, 0.0)) for _ in order]
        x, steps = adaptive(letters, props, lambda _, p=p: dict.fromkeys(p, 0.0))
        assert x == p[0] and len(steps) == 2
    print("Exact decisions and skipped-query extremes", n)


if __name__ == "__main__":
    tests()
