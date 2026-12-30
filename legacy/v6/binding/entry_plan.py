"""Freeze a post hoc public-memory follow-up before its GPU comparisons.

Controlled B already informed both ideas. It cannot become a fresh test.
The same hypotheses will be carried into NatRel. Its inventories, coverage
checks and archived references are known but the new neural runs are unseen.
"""

import argparse
from pathlib import Path

from . import entry_generate as run
from . import entry_state as state
from . import retention as r
from . import retention_lock as parent
from .freeze import commit, hashof, load

FILE = state.BASE / "post-hoc-plan.json"
ROOT = Path(__file__).resolve().parent
SAMPLES = 20000
SEED = 643830
WRITE = (
    ("plain", "carry"),
    ("weave", "plain"),
    ("weave", "weave-rotate"),
    ("inline", "before"),
    ("inline", "inline-rotate"),
    ("inline", "plain"),
    ("both", "inline"),
    ("both", "both-rotate"),
    ("both", "plain"),
)
READ = (
    ("bridge", "carry"),
    ("bridge-field", "bridge"),
    ("bridge-field", "bridge-any"),
    ("bridge-field", "carry-field"),
    ("bridge-field", "overlap-field"),
    ("bridge-field", "repeat-bridge-field"),
    ("overlap-field", "overlap"),
    ("carry-field", "carry"),
    ("repeat-bridge-field", "repeat-bridge"),
)
MEMO = {
    "dev": (
        "96d435b5f2b49d5db4c3cc1514c57bd5cba9bfc5b2d7c0f93540536c67d003d3",
        "7c902921da428a4164daf5801810a63b62f1b553fd90f4e09c3387b8a4922323",
    ),
    "B": (
        "60a04ebeabd11730b92ac14d2329932ad42579e39b1dc009dbaedd86f3527bc5",
        "3ff42c413cb876d50714128f4578b027610e1d0efd592beb7361b5665676786d",
    ),
    "nat": (
        "24c51f9427574f4290ad44bcae601d5f80d431b39093a2fcfa490b78d88057dc",
        "9550b6ebe6bbfb8440718a7df9c7860ca89a43503a9db0a924a8fcdf4270dcd1",
    ),
}


def tests():
    return [(f"{b}/{a}", f"{b}/{c}") for b in parent.SIZES for a, c in WRITE + READ]


def spec():
    a = tests()
    choices = parent.FIRST + run.READERS + run.WRITERS
    assert len(a) == len(set(a)) == 36
    assert all(key.split("/")[1] in choices for test in a for key in test)
    assert len(set(choices)) == len(choices)
    before = "e6078122a3d32550eb455f955a7424ff537742f8e19993ae30cc5e09084352c8"
    assert hashof(load(state.BASE / "repair-limit" / "B" / before / "report.json")) == before
    modules = (
        "entry_plan.py",
        "entry_run.sh",
        "entry_state.py",
        "entry_order.py",
        "entry_domain.py",
        "entry_ceiling.py",
        "entry_generate.py",
        "entry_repair.py",
        "entry_check.py",
        "relation_scores.py",
        "relation_verify.py",
        "relation_run.py",
        "relation_store.py",
    )
    return dict(
        post_hoc=True,
        prior=parent.check(),
        ceiling=before,
        slots=MEMO,
        source={k: r.identity(str(ROOT / k)) for k in modules},
        labels=choices,
        models=parent.SIZES,
        sets=parent.SPLITS,
        bootstrap=SAMPLES,
        seed=SEED,
        contrasts=a,
        motivation="Prior public B outputs and rule-based solutions on B and NatRel were inspected. "
        "We saw 524 wrong field values in B at 4B and the near-ceiling 8B span result. "
        "Additional inspection includes visible inventories and their matched layouts, "
        "output-coverage audits on both datasets and CPU development pilots. "
        "These post hoc experiments do not replace the 18 prior contrasts.",
        write="Plain bulk encodes the unmodified inventory. Weave temporarily writes each value "
        "after its first associated subject, reorders back and relocates keys. "
        "Inline temporarily precedes the value by the subject and title. Before moves "
        "the exact same extra tokens before the inventory. Both also cues each subject "
        "with its assigned value and field. Rotate changes assignments before writing. "
        "Every condition restores the exact inventory IDs, order, positions and K slots. "
        "Full history and temporary ID layouts are discarded. Relative to token-wise "
        "teacher forcing, there can be numerical differences even with no intervention.",
        read="Re-read only when no permitted value is mentioned in the original answer. "
        "Greedy constrained selection along the token trie of every field (any) "
        "or of the matching field alone (field). Inventory is unpaired. "
        "This reader stores K extra int32s in addition to the K contextual slots. "
        "The public question and the original reader string are unchanged. "
        "Replay the first four cache methods, reuse recorded initial answers for all cases. "
        "Reconstruct an identical cache recipe only on branches with an eligible correction. "
        "Audit preservation separately from the measured number of recoveries. "
        "Coverage was perfect in the two public batteries, not assumed elsewhere.",
        report="Mean joint accuracy on changed questions (mean of two pairs per history), "
        "unchanged, single item, and all eight. Simultaneous intervals for 36 planned "
        "pairwise differences at each split using the prior source-pair bootstrap routine. "
        "Stratify by size, no universal claims. Controlled and NatRel tests are separate.",
    )


def verify():
    recorded = load(FILE)
    assert hashof(recorded) == hashof(spec())
    return hashof(recorded)


def register():
    assert not FILE.exists() and not run.HERE.exists()
    assert not (parent.generation.LOCATION / "nat").exists()
    commit(FILE, spec())
    return verify()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "register", "verify"))
    choice = p.parse_args().action
    print({"check": lambda: hashof(spec()), "register": register, "verify": verify}[choice]())
