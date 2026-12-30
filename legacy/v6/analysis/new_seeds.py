"""Vanilla GRPO at 4B with seeds outside the protocol, to see how often a full run loses the voice.

The recipe is that of the first three seeds. The new seeds are allowed in this process only, so the files behind the
test lock stay as they are. Development readings only (docs/experiment/2026-12-28_cross.md, 19:48).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.new_seeds 20261210
"""

import argparse

from patientrsi import cli
from patientrsi.protocol import CONFIG, SEEDS

NEW = (20261210, 20261211, 20261212)
MICRO = 4  # as in the first three seeds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=NEW)
    seed = p.parse_args(argv).seed
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml: the runs of the paper's first seeds must not get new members")
    SEEDS.append(seed)
    cli.main(["train", "vanilla", "--seed", str(seed), "--micro", str(MICRO)])


if __name__ == "__main__":
    main()
