"""Is a sum of two updates better than tossing a coin between the two policies for every reply?

If each reply comes from Vanilla GRPO with probability p and from intervention 3 otherwise, both DA and manner
recognition lie between those of the two policies. The expected values follow exactly from the stored readings: manner
recognition is linear in p, and DA is a mean over pairs of replies. We take the p at which the coin reaches the DA of
the sum and compare manner recognition there. All readings are by Qwen3-14B on the development cases.

The replies of a coin cannot carry more information about the manner than the two policies do on average, because
mutual information is convex in the channel for a fixed input. ``ceiling`` compares the information in the replies of
the sum (``analysis.information``) with this bound at the same share.

    $OCD_PY -m analysis.coin
"""

import argparse
import json
from statistics import mean

import numpy as np

from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, NULL, direction
from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS

from .acl_stats import paired, read_part
from .cross import FOUR, OLD, RUNS, load

PROTOCOL = "J14-standard-sample"


def crossed(first, second):
    """Patient -> [PS with both replies from the first policy, from one each, from the second], averaged over R1-R8."""
    out = {}
    for x, y in zip(first, second, strict=True):
        if x["family"] == NULL:
            continue
        s = direction(x["base_family"])
        mixed = (metrics.ps(x["m_a"], y["m_b"], s) + metrics.ps(y["m_a"], x["m_b"], s)) / 2
        out.setdefault(x["patient_id"], []).append([x["ps"], mixed, y["ps"]])
    if any(len(v) != len(FAMILIES) for v in out.values()):
        raise ValueError("Expected one contrast per family and patient")
    return {p: np.mean(v, axis=0) for p, v in out.items()}


def toss(parts, p):
    """Expected DA of every patient if a reply comes from the first policy with probability p."""
    return {k: float(v @ [p * p, 2 * p * (1 - p), (1 - p) ** 2]) for k, v in parts.items()}


def matching(parts, target):
    """The smallest p at which the coin reaches the DA of the sum, or None."""
    for p in np.linspace(0, 1, 1001):
        if mean(toss(parts, p).values()) >= target:
            return float(p)
    return None


def compare(parts, manners, total):
    p = matching(parts, total["DA"])
    if p is None:
        return None
    coin = {k: p * manners[0][k] + (1 - p) * manners[1][k] for k in manners[0]}
    return dict(p=p, manner=mean(coin.values()), gain=coin)


def ceiling(voices, p, total):
    """Information per case of the sum minus the most a coin with share ``p`` could have, as a paired difference."""
    bound = {i: p * x + (1 - p) * y for i, (x, y) in enumerate(zip(*voices, strict=True))}
    return mean(bound.values()), paired([dict(enumerate(total))], [bound])


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    items = design("dev", "core")[1]
    sums, coins = [], []
    stored = RUNS / FOUR / "information" / "summary.json"
    known = json.loads(stored.read_text()) if stored.exists() else {}
    for seed in SEEDS:
        found = [load(OLD, f"vanilla-{seed}", "dev"), load(FOUR, f"balanced-{seed}", "dev")]
        total = load(FOUR, f"sum50_75-{seed}", "dev")
        if not all(x and "manner" in x for x in (*found, total)):
            continue
        rows = [read_part("dev", n, "core", PROTOCOL) for n in (f"{OLD}/vanilla-{seed}", f"{FOUR}/balanced-{seed}")]
        assert len(rows[0]) == len(items)
        parts = crossed(*rows)
        for k in (0, 1):
            assert abs(mean(v[2 * k] for v in parts.values()) - found[k]["DA"]) < 1e-9
        got = compare(parts, [x["manner_by"] for x in found], total)
        if got is None:
            print(seed, "the coin never reaches the DA of the sum")
            continue
        d = paired([total["manner_by"]], [got["gain"]])
        print(
            f"{seed} DA {100 * total['DA']:.1f}: sum {100 * total['manner']:.1f}, coin {100 * got['manner']:.1f} with "
            f"{100 * got['p']:.0f}% Vanilla GRPO, {100 * d['delta']:+.1f} {[round(100 * c, 1) for c in d['ci']]}"
        )
        sums.append(total["manner_by"]), coins.append(got["gain"])
        names = [f"{OLD}--vanilla-{seed}", f"{FOUR}--balanced-{seed}", f"{FOUR}--sum50_75-{seed}"]
        for kind in ("trained", "new"):
            voices = [known.get(f"{n}-{kind}", {}).get("voice") for n in names]
            if all(voices):
                *ends, own = (v["cases"] for v in voices)
                bound, d = ceiling(ends, got["p"], own)
                print(
                    f"    {kind} manners: {mean(own):.2f} bits, a coin at most {bound:.2f}, {d['delta']:+.2f} "
                    f"{[round(c, 2) for c in d['ci']]}"
                )
    if len(sums) > 1:
        d = paired(sums, coins)
        print(f"{len(sums)} seeds {100 * d['delta']:+.1f} {[round(100 * c, 1) for c in d['ci']]}")


if __name__ == "__main__":
    main()
