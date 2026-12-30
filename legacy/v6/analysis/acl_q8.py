"""Use the already loaded 8B reader as a standard prompted reference patient."""

import sys

from patientrsi.evaluate import generate
from patientrsi.protocol import EVAL, JUDGES, pool


class Existing8B:
    def generate(self, rows, name):
        assert name == "q8"
        return pool().generate(
            "judge", JUDGES["judge"], [dict(messages=r["messages"], seed=r["seed"]) for r in rows], EVAL
        )


if __name__ == "__main__":
    for part in sys.argv[2:] or ("core", "slots"):
        generate(Existing8B(), sys.argv[1], "q8", part)
