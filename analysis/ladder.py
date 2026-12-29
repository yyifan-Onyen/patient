"""Which KL strength may go on to the other seeds? The rule was fixed before the weaker strengths were read.

A strength passes on the first seed if DA is at most five points below the mean of the six complete Vanilla runs, manner
recognition at most three points below the untrained patient, and the voice is not lost (docs/experiment/
2026-12-28_cross.md, 2026-12-29 13:15). If several pass, the one with the highest manner recognition is chosen.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.ladder
"""

from statistics import mean

from patientrsi.protocol import SEEDS

from .cross import FOUR, OLD, load
from .tether import BETA
from .verdict import FULL, read, strength

LADDER = ("kl01", "kl02", "kl05")


def choose(first, vanilla, base_manner):
    """The chosen strength or None. ``first`` maps a strength to the reading of its first seed."""
    passed = {k: r for k, r in first.items() if strength([r], vanilla, base_manner)["passed"]}
    return max(passed, key=lambda k: passed[k]["manner"]) if passed else None


def main():
    first = {k: read(FOUR, f"{k}-{SEEDS[0]}", "4B") for k in LADDER}
    if missing := [k for k, r in first.items() if r is None]:
        raise SystemExit(f"not read yet: {missing}")
    vanilla = [read(run, name, "4B")["DA"] for run, name in FULL["4B"]]
    base = load(OLD, "base", "dev")["manner"]
    print("bounds: DA", round(100 * mean(vanilla) - 5, 1), "manner", round(100 * base - 3, 1))
    for k, r in first.items():
        got = strength([r], vanilla, base)
        print(k, BETA[k], {x: round(100 * r[x], 1) for x in ("DA", "manner")}, "lost" if r["lost"] else "kept", got)
    print("chosen", choose(first, vanilla, base) or "none")


if __name__ == "__main__":
    main()
