"""Vanilla GRPO with the rewards shuffled inside every group: the same kind of update, but it rewards nothing.

Does the voice need a reward to be lost? Each group keeps its rewards, so groups are silent or not as in Vanilla GRPO and
the advantages have the same sizes, but which reply receives which reward is random. If the voice is lost here too, the
updates alone wear it down. If it stays, what the reward favors matters. The stored rewards are the shuffled ones, and
the readings beside them give the true ones. Predictions were written down before any run
(docs/experiment/2026-12-28_cross.md).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.placebo --seed 20261207
"""

import argparse

import numpy as np

from ocd_bench import sampling
from ocd_bench.store import cached
from patientrsi import online, train
from patientrsi.protocol import CONFIG, ROOT, SEEDS, K

MICRO = 4  # as in the 4B runs of Vanilla GRPO
RECIPE = dict(reward="Vanilla GRPO, shuffled inside each group")


def shuffled(credit, seed):
    """``credit`` with its rewards permuted inside each group. An item meets the same permutation in every restart."""

    def scores(method, item, *rest, **options):
        out = credit(method, item, *rest, **options)
        rng = np.random.default_rng(sampling.row_seed(seed, item["item_id"], "placebo"))
        return [float(x) for i in range(0, len(out), K) for x in rng.permutation(out[i : i + K])]

    return scores


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = p.parse_args(argv)
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml")
    name = f"shuffled-{args.seed}"
    cached(ROOT / name / "recipe.json", RECIPE, lambda: RECIPE)
    online.credit = shuffled(online.credit, args.seed)
    train.train("vanilla", args.seed, micro=MICRO, tag=name)


if __name__ == "__main__":
    main()
