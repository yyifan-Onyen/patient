"""The strength of the listener penalty by the rule that was written down before any run (docs, 29 Dec, 17:2x).

First gamma = 1 on the first 4B seed. If all three conditions of a remedy hold, it is chosen. If the voice falls short,
gamma = 3 follows, and if only the reaction does, gamma = 0.3. No third strength is tried.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.listen_rule     # prints "run KIND", "chosen KIND" or "none"
"""

from patientrsi.protocol import SEEDS

from .cross import FOUR
from .tradeoff import FLOOR


def checks(reading):
    """Whether one reading of ``analysis.verdict`` reaches the bounds on the reaction and on the voice."""
    da, manner = (100 * reading[k] for k in ("DA", "manner"))
    return dict(reaction=da >= FLOOR[0], voice=manner >= FLOOR[1] and not reading["lost"])


def decide(read):
    """``read`` maps a kind to its reading or None."""
    first = read("listen1")
    if first is None:
        return "run listen1"
    got = checks(first)
    if all(got.values()):
        return "chosen listen1"
    second = "listen03" if got["voice"] else "listen3"
    reading = read(second)
    if reading is None:
        return f"run {second}"
    return f"chosen {second}" if all(checks(reading).values()) else "none"


def main():
    from .verdict import read

    found = {}
    print(decide(lambda kind: found.setdefault(kind, read(FOUR, f"{kind}-{SEEDS[0]}", "4B"))))
    for kind, r in found.items():
        if r:
            print("#", kind, {k: round(r[k], 3) for k in ("DA", "manner", "accuracy", "joint", "case")}, r["lost"])


if __name__ == "__main__":
    main()
