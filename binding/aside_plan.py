"""Freeze the entire minimal-pair study before any inference or new rendering."""

import argparse
from functools import lru_cache

from . import aside_score as s
from .assessment import identity
from .freeze import commit, hashof, load

a = s.corpus
PLAN = a.ROOT / "comparisons.json"


def specify():
    return dict(
        code=identity(__file__),
        programs={m.__name__: identity(m.__file__) for m in (a, s, s.ceiling, s.rules, s.reader)},
        reading=s.reader.setup(),
        known="Earlier Mistral and prefix experiments including original test aggregates, "
        "the 4B prefix results, and the fact that the task lexicon matched 633 of 640. "
        "Shape checks and mock readers on the 80 old development pairs only. No new scores.",
        groups="80 old pairs for development. Remaining 96 unseen disputed value pairs "
        "per domain, 384 total. Conditional on domain and the two constructions, "
        "6 pairs per cell. Same vocabularies. Third values and roles may repeat.",
        inputs="Two recordings, sorted unordered lists of roles and values, query frames. "
        "Each file states a bijection. The two assignments disagree on two of three roles. "
        "No proposed word, companion phrasing, latent order, presentation code or label.",
        outcome="Every role correct in both records across both constructions and six lexical "
        "permutations. Require all 72. Each exact retrieval permits verification of any of "
        "the three suggested values. No sampling of free replies.",
        method=s.rules.PRIMARY,
        models=list(s.METHODS),
        rule="Double-center each 3x3 score matrix for a direction, file and permutation. "
        "Divide by the maximum of its Euclidean norm and 1e-9. Align via the inverse label "
        "permutation, average the sum of the two directions and maximize total score over "
        "the 18 feasible assignments. Ties use alphabetical role and first-note value order.",
        comparisons=[list(t) for t in s.FAMILY],
        simulations=s.PASSES,
        seed=s.SEED,
        statistics="Report all rates. Exact two-sided source sign tests conditional on "
        "discordance, Holm over 32 at .05. Simultaneous max standardized bootstrap "
        "bands within domain x wording pair on fresh records, suppress constant columns. "
        "Separate two-sided Hoeffding check across 32 under independent drawings of layout, "
        "role and third word conditional on the 384 pairs and their strata.",
        upper="A separate grammar-specific parser reads every record as a check "
        "and upper reference. Disclose this privileged comparison even if perfect.",
        assertions="No claim of new vocabulary, unseen construction types or semantic "
        "faithfulness of free text. Descriptive on old pairs, no retuning of the comparisons.",
    )


@lru_cache
def verify():
    plan = specify()
    assert load(PLAN) == plan
    return hashof(plan)


def register():
    assert not PLAN.exists() and not (a.ROOT / "scores").exists() and not s.ROOT.exists()
    assert not (a.ROOT / "new.json").exists()
    commit(PLAN, specify())
    return verify()


def render():
    ident = verify()
    data = a.inspect_records("new")
    n = s.ceiling.check(a.designs("new"))
    assert n == 12 * data["n"] == 4608
    results = dict(plan=ident, sample=data, checked=n)
    commit(a.ROOT / "new.json", results)
    return hashof(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("register", "verify", "render"))
    mode = p.parse_args().cmd
    print(mode, dict(register=register, verify=verify, render=render)[mode]())
