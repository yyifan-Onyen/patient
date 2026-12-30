"""May another seed of a remedy be trained? No, once a finished seed has lost the voice, since all seeds must keep it.

Exit code 0 allows the run, 1 stops it (rule of 00:06 on 2026-12-29, docs/experiment/2026-12-28_cross.md).

    $OCD_PY -m analysis.early kl05
"""

import argparse

from patientrsi.protocol import SEEDS

from .cross import FOUR
from .verdict import read

BOUND = ("manner", "near", "kl01", "kl02", "kl05")


def allowed(kind, found):
    return kind not in BOUND or not any(r["lost"] for r in found)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind")
    kind = p.parse_args().kind
    found = [r for s in SEEDS if (r := read(FOUR, f"{kind}-{s}", "4B"))]
    print(kind, [(r["name"], "lost" if r["lost"] else "kept") for r in found])
    raise SystemExit(0 if allowed(kind, found) else 1)


if __name__ == "__main__":
    main()
