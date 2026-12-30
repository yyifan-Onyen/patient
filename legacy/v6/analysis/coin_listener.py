"""Is a sum still better than its coin for new manners, and for a listener who hears several replies?

``analysis.coin`` compares the two on the trained manners, one reply at a time. Here 24 development cases are each
played in four manners, and the classifier of ``analysis.listener`` hears one or twelve replies of a patient. The coin
has the share of Vanilla GRPO that ``analysis.coin`` found on development cases. It is tossed for every reply, and the
classifier learns from the replies of the coin itself.

    $OCD_PY -m analysis.coin_listener --size 4B
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np

from . import coin, unseen
from .acl_stats import paired
from .cross import FOUR, RUNS
from .listener import heard, scored, spoken

TOSSES = 2
HEARD = (1, 12)


def curve(names, share, seed, kind, toss):
    """Case -> accuracy after 1, 2, ... replies: of the sum without a ``toss``, of the coin with one."""
    first, second, total = (spoken(n, kind) for n in names)
    if not (first and second and total):
        return None
    if toss is not None:
        if [(r["line"], r["manner"]) for r in first] != [(r["line"], r["manner"]) for r in second]:
            raise ValueError("The two policies answered different prompts")
        pick = np.random.default_rng([seed, toss]).random(len(first)) < share
        total = [a if k else b for a, b, k in zip(first, second, pick, strict=True)]
    return {c: list(map(float, v)) for c, v in heard(scored(total)).items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("4B", "8B"), default="4B")
    p.add_argument("--fresh", action="store_true", help="the 4B sums of runs that did not choose the weights")
    args = p.parse_args()
    shares = {e["name"]: e["p"] for e in coin.stored(args.size, "dev", args.fresh)}
    jobs = {
        (names[2][1], kind, toss): (["/".join(n) for n in names], shares[names[2][1]], seed, kind, toss)
        for seed, names in coin.triples(args.size, "dev", args.fresh)
        if shares.get(names[2][1]) is not None
        for kind in ("trained", "new")
        for toss in (None, *range(TOSSES))
    }
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = str(unseen.THREADS)
    with ProcessPoolExecutor(unseen.WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        got = dict(zip(jobs, pool.map(curve, *zip(*jobs.values(), strict=True)), strict=True))
    out = {}
    for kind in ("trained", "new"):
        names = [n for n in dict.fromkeys(k[0] for k in jobs) if got[n, kind, None]]
        for n in HEARD:
            own = [{c: v[n - 1] for c, v in got[x, kind, None].items()} for x in names]
            tossed = [{c: mean(got[x, kind, t][c][n - 1] for t in range(TOSSES)) for c in own[0]} for x in names]
            for label, i in [*((x, [k]) for k, x in enumerate(names)), ("mean", range(len(names)))]:
                a, b = [own[k] for k in i], [tossed[k] for k in i]
                if not a:
                    continue
                d = paired(a, b)
                level = [100 * mean(mean(x.values()) for x in y) for y in (a, b)]
                out[f"{label}, {kind}, {n}"] = dict(sum=level[0], coin=level[1], delta=d["delta"], ci=d["ci"])
                print(
                    f"{label:18s} {kind:8s} {n:2d} replies: sum {level[0]:.1f} coin {level[1]:.1f} "
                    f"{100 * d['delta']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"
                )
    name = f"{args.size}-listener{'-other' if args.fresh else ''}.json"
    (RUNS / FOUR / "coin" / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
