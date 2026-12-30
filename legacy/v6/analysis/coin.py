"""Is a sum of two updates better than tossing a coin between the two policies for every reply?

If each reply comes from Vanilla GRPO with probability p and from intervention 3 otherwise, both DA and manner
recognition lie between those of the two policies. The expected values follow exactly from the stored readings: manner
recognition is linear in p, and DA is a mean over pairs of replies. We take the p at which the coin reaches the DA of
the sum and compare manner recognition there. All readings are by Qwen3-14B.

The replies of a coin cannot carry more information about the manner than the two policies do on average, because
mutual information is convex in the channel for a fixed input. ``ceiling`` compares the information in the replies of
the sum (``analysis.information``) with this bound at the same share. ``mixed`` draws the replies of such a coin for the
text classifier, which learns from the replies it is tested on and so has to be trained on the mixture itself.

Every comparison is stored, and ``--table`` writes the table from what is there.

    $OCD_PY -m analysis.coin
    $OCD_PY -m analysis.coin --split test
    $OCD_PY -m analysis.coin --table
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch

from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, NULL, direction
from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS

from . import classifier
from .acl_stats import paired, read_part
from .acl_tables import write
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


def measure(seed, policies, split):
    """One sum against its coin: every measure per patient, or per case for the information."""
    torch.set_num_threads(4)  # the number of threads moves the classifier by about 0.1 points, so it is fixed
    *found, total = (load(*p, split) for p in policies)
    if not all(x and "manner" in x for x in (*found, total)):
        return None
    rows = [read_part(split, "/".join(p), "core", PROTOCOL) for p in policies[:2]]
    assert len(rows[0]) == len(design(split, "core")[1])
    parts = crossed(*rows)
    for k in (0, 1):
        assert abs(mean(v[2 * k] for v in parts.values()) - found[k]["DA"]) < 1e-9
    out = dict(name=policies[2][1], DA=total["DA"], p=None)
    got = compare(parts, [x["manner_by"] for x in found], total)
    if got is None:
        return out
    out |= dict(p=got["p"], manner=[total["manner_by"], got["gain"]])
    out["classifier"] = list(heard(["/".join(p) for p in policies], got["p"], seed, split))
    return out


def information(entry, policies):
    """Adds the bits of the sum and the bound of the coin, once ``analysis.information`` has read all three policies."""
    stored = RUNS / FOUR / "information" / "summary.json"
    known = json.loads(stored.read_text()) if stored.exists() else {}
    names, bits = ["--".join(p) for p in policies], {}
    for kind in ("trained", "new"):
        voices = [known.get(f"{n}-{kind}", {}).get("voice") for n in names]
        if all(voices) and entry["p"] is not None:
            *ends, own = (v["cases"] for v in voices)
            bound, d = ceiling(ends, entry["p"], own)
            bits[kind] = dict(sum=mean(own), coin=bound, delta=d["delta"], ci=d["ci"])
    return entry | dict(bits=bits)


def folder(size, split, fresh=False):
    return RUNS / FOUR / "coin" / f"{size}-{split}{'-other' if fresh else ''}.json"


def stored(size, split, fresh=False):
    """The stored comparisons. The information comes from development cases and is added when it is read."""
    path = folder(size, split, fresh)
    entries = json.loads(path.read_text()) if path.exists() else []
    policies = {p[2][1]: p for _, p in triples(size, split, fresh)}
    return [information(e, policies[e["name"]]) if split == "dev" else e | dict(bits={}) for e in entries]


def show(entries):
    percent = lambda pair: f"{100 * mean(pair[0].values()):.1f}, coin {100 * mean(pair[1].values()):.1f}"  # noqa: E731
    span = lambda d: f"{100 * d['delta']:+.1f} {[round(100 * c, 1) for c in d['ci']]}"  # noqa: E731
    for e in entries:
        if e["p"] is None:
            print(e["name"], "the coin never reaches the DA of the sum")
            continue
        print(f"{e['name']} DA {100 * e['DA']:.1f}, coin with {100 * e['p']:.0f}% Vanilla GRPO")
        for label in ("manner", "classifier"):
            print(f"    {label}: sum {percent(e[label])}, {span(paired(*([x] for x in e[label])))}")
        for kind, b in e["bits"].items():
            gap = f"{b['delta']:+.2f} {[round(c, 2) for c in b['ci']]}"
            print(f"    {kind} manners: {b['sum']:.2f} bits, a coin at most {b['coin']:.2f}, {gap}")
    done = [e for e in entries if e["p"] is not None]
    if len(done) > 1:
        for label in ("manner", "classifier"):
            print(f"{label}, {len(done)} sums {span(paired(*map(list, zip(*(e[label] for e in done), strict=True))))}")


def table(blocks):
    """``blocks``: title -> (entries, names of the rows). A block without entries is left out."""

    def cells(entries, label):
        d = paired(*map(list, zip(*(e[label] for e in entries), strict=True)))
        own, coin = (100 * mean(mean(e[label][k].values()) for e in entries) for k in (0, 1))
        delta, low, high = (100 * x for x in (d["delta"], *d["ci"]))
        return f"${own:.1f}$ & ${coin:.1f}$ & ${delta:+.1f}$ $[{low:+.1f},{high:+.1f}]$"

    def bits(entries):
        got = [e["bits"].get("trained") for e in entries]
        return " & ".join(f"${mean(b[k] for b in got):.2f}$" if all(got) else "--" for k in ("sum", "coin"))

    def row(name, entries):
        da, share = (100 * mean(e[k] for e in entries) for k in ("DA", "p"))
        return (
            rf"{name} & ${da:.1f}$ & ${share:.0f}$ & {cells(entries, 'manner')} & {cells(entries, 'classifier')} "
            rf"& {bits(entries)} \\"
        )

    lines = []
    for title, (entries, names) in blocks.items():
        if not entries:
            continue
        lines += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        lines += [row(names[e["name"]], [e]) for e in entries] + [row("Mean", entries)]
    return [
        r"\begin{table*}[t]",
        r"\caption{Is a sum better than switching between its two policies? The coin answers each prompt with "
        r"Vanilla GRPO or intervention 3, and Share is the probability of Vanilla GRPO (\%) that gives it the DA of "
        r"the sum. Manner and Classifier are the accuracies of Qwen3-14B and of the text classifier (\%), with 95\% "
        r"intervals over patients. Bits is the information of a reply about the trained manners on 24 development "
        r"cases, for the coin an upper bound. The first seed chose the weights at 4B. Other runs pair the runs 4 to 6 "
        r"of Vanilla GRPO with the second and the third run of intervention 3.}\label{tab:coin}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccccc@{}}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{\textbf{Manner}} & \multicolumn{3}{c}{\textbf{Classifier}} "
        r"& \multicolumn{2}{c}{\textbf{Bits}} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
        r"\textbf{Sum} & DA & Share & Sum & Coin & Diff. & Sum & Coin & Diff. & Sum & Coin \\",
        *lines,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def names(size, split, fresh=False):
    """Name of every sum in the table."""
    if not fresh:
        return {p[2][1]: f"Seed {i}" for i, (_, p) in enumerate(triples(size, split), 1)}
    number = {s: i for i, s in enumerate((*SEEDS, *NEW), 1)}
    return {
        f"{kind}-{seed}": f"Runs {number[seed]} and {number[other]}" for kind, other in FRESH.items() for seed in NEW
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("4B", "8B"), default="4B")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--fresh", action="store_true", help="sums of runs that did not choose the weights, 4B dev")
    p.add_argument("--table", action="store_true", help="only write the table from the stored comparisons")
    args = p.parse_args()
    if args.fresh and (args.size, args.split) != ("4B", "dev"):
        p.error("the fresh sums were read on development cases at 4B only")
    if not args.table:
        jobs = triples(args.size, args.split, args.fresh)
        with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
            found = [f.result() for f in [pool.submit(measure, seed, x, args.split) for seed, x in jobs]]
        path = folder(args.size, args.split, args.fresh)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps([e for e in found if e]))
        return show(stored(args.size, args.split, args.fresh))
    keys = {
        "Qwen3-4B, 60 development cases": ("4B", "dev"),
        "Qwen3-4B, 60 development cases, other runs": ("4B", "dev", True),
        "Qwen3-4B, 240 test cases": ("4B", "test"),
        "Qwen3-8B, 60 development cases": ("8B", "dev"),
        "Qwen3-8B, 240 test cases": ("8B", "test"),
    }
    write("coin", table({title: (stored(*key), names(*key)) for title, key in keys.items()}))


if __name__ == "__main__":
    main()
