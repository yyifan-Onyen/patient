"""Is a sum of two updates better than tossing a coin between the two policies for every reply?

If each reply comes from Vanilla GRPO with probability p and from intervention 3 otherwise, both DA and manner
recognition lie between those of the two policies. The expected values follow exactly from the stored readings: manner
recognition is linear in p, and DA is a mean over pairs of replies. We take the p at which the coin reaches the DA of
the sum and compare manner recognition there. All readings are by Qwen3-14B.

The replies of a coin cannot carry more information about the manner than the two policies do on average, because
mutual information is convex in the channel for a fixed input. ``ceiling`` compares the information in the replies of
the sum (``analysis.information``) with this bound at the same share. ``mixed`` draws the replies of such a coin for the
text classifier, which learns from the replies it is tested on and so has to be trained on the mixture itself.

    $OCD_PY -m analysis.coin
    $OCD_PY -m analysis.coin --split test
"""

import argparse
import json
from statistics import mean

import numpy as np
import torch

from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, NULL, direction
from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS

from . import classifier
from .acl_stats import paired, read_part
from .cross import EIGHT, FOUR, OLD, RUNS, load
from .new_seeds import NEW
from .soup import FRESH, READ

PROTOCOL = "J14-standard-sample"
TOSSES = 4
# Folder of Vanilla GRPO, and of intervention 3 and the sum.
FOLDERS = {
    ("4B", "dev"): (OLD, FOUR),
    ("4B", "test"): (OLD, READ[FOUR]),
    ("8B", "dev"): (EIGHT, EIGHT),
    ("8B", "test"): (EIGHT, READ[EIGHT]),
}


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


def mixed(first, second, p, seed):
    """The replies of a coin with share ``p`` of the first policy. Both lists hold the same patients in one order."""
    if [r["patient"] for r in first] != [r["patient"] for r in second]:
        raise ValueError("The two policies answered different items")
    pick = np.random.default_rng(seed).random(len(first)) < p
    return [a if k else b for a, b, k in zip(first, second, pick, strict=True)]


def heard(names, p, seed, split):
    """Classifier accuracy per patient for the sum and, averaged over several tosses, for the coin."""
    (one, style), (two, _), (own, _) = (classifier.load(n, split) for n in names)
    runs = [classifier.score(mixed(one, two, p, [seed, toss]), style) for toss in range(TOSSES)]
    return classifier.score(own, style), {k: mean(r[k] for r in runs) for k in style}


def triples(size, split, fresh=False):
    """Seed of the tosses, then Vanilla GRPO, intervention 3 and their sum. ``fresh`` takes the runs that did not choose
    the weights, each Vanilla GRPO with two runs of intervention 3."""
    if fresh:
        return [
            (seed, [(FOUR, f"vanilla-{seed}"), (FOUR, f"balanced-{other}"), (FOUR, f"{kind}-{seed}")])
            for kind, other in FRESH.items()
            for seed in NEW
        ]
    first, second = FOLDERS[size, split]
    return [(s, [(first, f"vanilla-{s}"), (second, f"balanced-{s}"), (second, f"sum50_75-{s}")]) for s in SEEDS]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("4B", "8B"), default="4B")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--fresh", action="store_true", help="sums of runs that did not choose the weights, 4B dev")
    args = p.parse_args()
    if args.fresh and (args.size, args.split) != ("4B", "dev"):
        p.error("the fresh sums were read on development cases at 4B only")
    items = design(args.split, "core")[1]
    torch.set_num_threads(4)
    sums, coins, sounds = [], [], []
    stored = RUNS / FOUR / "information" / "summary.json"
    known = json.loads(stored.read_text()) if stored.exists() else {}
    for seed, policies in triples(args.size, args.split, args.fresh):
        *found, total = (load(*p, args.split) for p in policies)
        if not all(x and "manner" in x for x in (*found, total)):
            continue
        rows = [read_part(args.split, "/".join(p), "core", PROTOCOL) for p in policies[:2]]
        assert len(rows[0]) == len(items)
        parts = crossed(*rows)
        for k in (0, 1):
            assert abs(mean(v[2 * k] for v in parts.values()) - found[k]["DA"]) < 1e-9
        got = compare(parts, [x["manner_by"] for x in found], total)
        if got is None:
            print(policies[2][1], "the coin never reaches the DA of the sum")
            continue
        d = paired([total["manner_by"]], [got["gain"]])
        print(
            f"{policies[2][1]} DA {100 * total['DA']:.1f}: sum {100 * total['manner']:.1f}, "
            f"coin {100 * got['manner']:.1f} with {100 * got['p']:.0f}% "
            f"Vanilla GRPO, {100 * d['delta']:+.1f} {[round(100 * c, 1) for c in d['ci']]}"
        )
        sums.append(total["manner_by"]), coins.append(got["gain"])
        sounds.append(heard(["/".join(p) for p in policies], got["p"], seed, args.split))
        d = paired(*([x] for x in sounds[-1]))
        print(
            f"    classifier: {100 * mean(sounds[-1][0].values()):.1f}, coin {100 * mean(sounds[-1][1].values()):.1f}, "
            f"{100 * d['delta']:+.1f} {[round(100 * c, 1) for c in d['ci']]}"
        )
        names = ["--".join(p) for p in policies]
        for kind in ("trained", "new"):  # development cases only
            voices = [known.get(f"{n}-{kind}", {}).get("voice") for n in names]
            if all(voices):
                *ends, own = (v["cases"] for v in voices)
                bound, d = ceiling(ends, got["p"], own)
                print(
                    f"    {kind} manners: {mean(own):.2f} bits, a coin at most {bound:.2f}, {d['delta']:+.2f} "
                    f"{[round(c, 2) for c in d['ci']]}"
                )
    if len(sums) > 1:
        for label, pair in (("Qwen3-14B", (sums, coins)), ("classifier", zip(*sounds, strict=True))):
            d = paired(*map(list, pair))
            print(f"{label}, {len(sums)} seeds {100 * d['delta']:+.1f} {[round(100 * c, 1) for c in d['ci']]}")


if __name__ == "__main__":
    main()
