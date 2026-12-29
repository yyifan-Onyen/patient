"""Vanilla GRPO whose training prompts repeat the manner right before the reply. The reward stays the same.

After Vanilla GRPO, the patient stops following the description on its card but follows it again, in part, when it is
repeated at the end of the prompt (``analysis.remind``). Here the sentence is there from the first update. If the policy
learns to ignore it as well, the cause is a reward that does not ask for the manner, and not the distance. ``near-SEED``
is evaluated with the same sentence, by ``analysis.remind generate``.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.near --seed 20261207
"""

import argparse

from ocd_bench import sampling
from ocd_bench.store import cached
from patientrsi import train
from patientrsi.protocol import CONFIG, ROOT, SEEDS

from .cross import EIGHT, FOUR
from .placebo import MICRO
from .remind import NOTE, described, remind

# Micro batches of the Vanilla runs that these are compared with. None is the default of the config.
MICROS = {FOUR: MICRO, EIGHT: None}
RECIPE = dict(reward="Vanilla GRPO", prompt=f"last clinician turn followed by {NOTE}")


def near(patient_rows):
    """``patient_rows`` with the note at the end of every prompt."""

    def rows(items, cards, *rest, **options):
        return remind(patient_rows(items, cards, *rest, **options), described(cards, items))

    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if CONFIG["run"] not in MICROS:
        raise SystemExit("Set PATIENT_CONFIG to four.yaml or eight.yaml")
    name = f"near-{args.seed}" + ("-smoke" if args.smoke else "")
    cached(ROOT / name / "recipe.json", RECIPE, lambda: RECIPE)
    sampling.patient_rows = near(sampling.patient_rows)
    train.train("vanilla", args.seed, smoke=args.smoke, micro=MICROS[CONFIG["run"]], tag=name)


if __name__ == "__main__":
    main()
