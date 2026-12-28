"""Descriptive intervals under hypothetical repetitions of the memo generator.

A supplementary calculation specified after the development summaries, the
8B base read almost complete and some prefix outputs already on disk. This
does not revise the original tests or their multiplicity correction.
"""

import argparse
from math import log

from . import memo_tests as core
from . import prefix_score as alt
from .assessment import identity
from .freeze import commit, hashof, load

ROOT = core.study.ROOT / "repeated-draw"
PLAN = ROOT / "terms.json"
ALPHA = 0.05
COUNT = 168
LOG = log(2 * COUNT / ALPHA)


def document():
    assert len(core.FAMILY) == len(alt.FAMILY) == 40
    assert 2 * (len(core.FAMILY) + len(alt.FAMILY)) + 8 == COUNT
    return dict(
        procedure=identity(__file__),
        original=core.study.lock(),
        other=alt.registration(),
        count=COUNT,
        alpha=ALPHA,
        factor=LOG,
        main=core.met.PRIMARY,
        contrasts=[list(t) for t in core.FAMILY + alt.FAMILY],
        known="Development activities and program outputs, some prefix scores (4B) written. "
        "A secondary sensitivity analysis. No change to prior registered tests.",
        design="Condition on the development value pairs in each of four domains. Sample 160 of "
        "the remaining 256 pairs uniformly without replacement per domain. Conditional "
        "on these, assume independent random roles, drafts and placements, following the "
        "same distribution at every index in a domain. Fixed inference and models.",
        tails="Invert exp(-n kl(observed||mean)) in both directions for the 8 primary rates "
        "and the paired wins and losses of all 80 differences. Reserve 0.05/336 for each tail. "
        "Bound a difference by subtracting endpoints. All groups weighted equally. "
        "Report even vacuous limits, no new hypothesis tests or rankings.",
    )


def verify():
    doc = document()
    assert load(PLAN) == doc
    return hashof(doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("save", "verify"))
    if p.parse_args().action == "save":
        assert not PLAN.exists() and not list((core.FOLDER / "test").glob("*.json"))
        assert not (alt.ROOT / "test" / "contrasts.json").exists()
        commit(PLAN, document())
    print(verify())
