"""Vanilla GRPO with a KL penalty toward the frozen base model at every token, at one of the listed strengths.

In a fully correct group the reward has no gradient, so the penalty is the only force there. Per token its gradient has
weight beta * (1 - p_base / p_policy). That is at most beta where the policy likes a token more than the base does, and
unbounded in size where the base likes it more. In expectation over tokens drawn from the policy this is the gradient of
KL(base || policy), which asks the policy to cover what the base would say. 0.05 is the value set in configs/four.yaml
before any run. After its first seed we added the weaker 0.02 and 0.01 and dropped 0.25, which was planned but never
trained. Everything else is Vanilla GRPO, and all runs are reported (docs/experiment/2026-12-28_cross.md, 13:15).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.tether kl05 --seed 20261207
"""

import argparse

from ocd_bench.store import cached
from patientrsi import train
from patientrsi.protocol import CONFIG, EXP, ROOT, SEEDS

from .new_seeds import NEW

BETA = {"kl01": 0.01, "kl02": 0.02, "kl05": 0.05}
MICRO = {"cross-4b": 4, "cross-8b": 1}  # as in the runs of Vanilla GRPO of that size


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strength", choices=BETA)
    p.add_argument("--seed", type=int, choices=(*SEEDS, *NEW), default=SEEDS[0])
    args = p.parse_args(argv)
    if CONFIG["run"] not in MICRO:
        raise SystemExit("Set PATIENT_CONFIG to four.yaml or eight.yaml")
    name = f"{args.strength}-{args.seed}"
    recipe = dict(reward="Vanilla GRPO", kl=BETA[args.strength])  # the run's spec does not hold the strength
    cached(ROOT / name / "recipe.json", recipe, lambda: recipe)
    EXP["kl"] = BETA[args.strength]
    train.train("vanilla_kl", args.seed, micro=MICRO[CONFIG["run"]], tag=name)


if __name__ == "__main__":
    main()
