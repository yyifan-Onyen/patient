"""Freeze the CarryKV follow-up before inspecting evaluation answers."""

import argparse
from pathlib import Path

from . import relation_lookup as lookup
from . import relation_run as generation
from . import retention as r
from .freeze import commit, hashof, load

SPLITS = ("B", "nat")
SIZES = (4, 8)
FIRST = ("carry", "overlap", "bridge", "repeat-bridge")
SECOND = ("match", "nearest", "rotate", "cue", "cue-rotate")
NETWORKS = (FIRST, SECOND)
COMPARISONS = (
    ("match", "carry"),
    ("match", "rotate"),
    ("match", "nearest"),
    ("cue", "carry"),
    ("cue", "cue-rotate"),
    ("bridge", "overlap"),
    ("repeat-bridge", "bridge"),
)
LOOKUPS = (("match", "given"), ("match", "nearest"), ("match", "unscoped"), ("match", "rotate"))
N = 20000
SEED = 528017
STAMP = r.HERE / "precommit.json"
DEV = "24d8e0bf98af58c5da3e734f27bc0c6bd9cb5054bc9ca84697721475394e1072"


def plan():
    src = Path(__file__).parent
    assert hashof(load(lookup.ROOT / "dev" / f"{DEV}.json")) == DEV
    assert all(x in generation.AVAILABLE for names in NETWORKS for x in names)
    return dict(
        source=r.REPO,
        archive=r.ARCHIVE,
        revision=r.REV,
        inputs=r.verify(),
        dev=DEV,
        code=generation.version()
        | {
            k: r.identity(str(src / k))
            for k in ("retention_lock.py", "relation_lookup.py", "test_relation_lookup.py", "relation_test.sh")
        },
        models={str(b): r.identity(str(r.attest(str(b)))) for b in SIZES},
        scope="Public controlled B (200) and NatRel (120). Prompt and official scoring unchanged.",
        disclosure=(
            "Aggregate paper results and public sample previews known (up to five NatRel examples). "
            "The lexical conventions and parser were developed on the public controlled development set. "
            "We inspected preliminary Qwen3 CPU development errors. Some pilots still running. "
            "No evaluation scores or evaluation assignments were used to choose among methods."
        ),
        limitations=(
            "All methods are conditional on the public unpaired inventory. "
            "Explicit text and lookup change the memory interface. "
            "Cue maintains the inventory positions while using extra prefill. "
            "History-only retention keeps source positions and rebases their keys. "
            "These are distinct interventions."
        ),
        benchmark={
            "H": FIRST,
            "M": SECOND,
            "rules": lookup.METHODS,
            "budget": "K inventory tokens, prefix excluded. Exact K except explicit text <= K.",
            "reader": "Qwen3 greedy top token, bfloat16 eager at batch 1, 16 generated tokens maximum.",
            "lookup": "Only new question text and decoded token buffer. No match or ties fail.",
            "primary": "Mean of two changed-target joint successes for each pair, average across pairs.",
            "secondary": "Pair retention for unchanged targets, single-branch accuracy, all eight correct.",
            "existing": "Reference CarryKV, SnapKV, and full history describe context. Check archived parity.",
        },
        tests=dict(
            neural=COMPARISONS,
            lookup=LOOKUPS,
            sizes=SIZES,
            splits=SPLITS,
            unit="Independent pair of histories. The four questions within each are dependent.",
            n=N,
            seed=SEED,
            scope=(
                "Simultaneous 95% max absolute studentized centered bootstrap within each split "
                "over 14 neural (seven by two sizes) and four lookup comparisons. "
                "If the observed paired difference has zero dispersion report counts and "
                "a finite-sample bound on the probability of any disagreement. "
                "Provide marginal descriptive intervals separately."
            ),
        ),
    )


def check(create=False):
    body = plan()
    if create:
        for data in (lookup.ROOT, generation.LOCATION):
            for split in SPLITS:
                assert not (data / split).exists()
        commit(STAMP, body)
    assert hashof(load(STAMP)) == hashof(body)
    return hashof(body)


def permitted(size, split, methods):
    check()
    assert size in SIZES and split in SPLITS and tuple(methods) in NETWORKS


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=("register", "verify"))
    print(check(a.parse_args().action == "register"))
