"""Is the voice lost only in fixed openings? Classify what comes after them, on the same draws of two policies.

Added after the results were known. Dropping the opening leaves nothing of a short reply, so two policies would be
compared on different questions. We therefore keep a draw only if both the untrained model and the trained one say at
least ``SKIP + WORDS`` words there, and compare the same words of both. Everything else follows ``classifier``.

    $OCD_PY -m analysis.after_opening acl21/base acl21/vanilla-20261207 --split test
"""

import argparse
import json
import re

import torch

from patientrsi.protocol import ROOT

from .acl_stats import paired
from .classifier import load, score

SKIP, WORDS = 5, 8


def count(text):
    return len(re.findall(r"[a-z']+", text.lower().replace("’", "'")))


def common(a, b, least=SKIP + WORDS):
    """The draws that are long enough in both policies."""
    if [r["patient"] for r in a] != [r["patient"] for r in b]:
        raise ValueError("Different questions")
    keep = [i for i in range(len(a)) if count(a[i]["text"]) >= least and count(b[i]["text"]) >= least]
    return [a[i] for i in keep], [b[i] for i in keep]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", metavar="RUN/NAME")
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    args = p.parse_args()
    torch.set_num_threads(4)
    base, style = load(args.base, args.split)
    for full in args.names:
        a, b = common(base, load(full, args.split)[0])
        x, y = (score(rows, style, WORDS, skip=SKIP) for rows in (a, b))
        d = paired([y], [x])
        low, high = (100 * v for v in d["ci"])
        out = dict(base=100 * sum(x.values()) / len(x), run=100 * sum(y.values()) / len(y), delta=100 * d["delta"])
        out |= dict(ci=[low, high], draws=len(a), of=len(base), patients=len(x))
        name = f"{args.split}-after-opening-{full.replace('/', '-')}.json"
        (ROOT / "classifier" / name).write_text(json.dumps(out))
        print(
            f"{args.split} {full:32s} untrained {out['base']:.1f} trained {out['run']:.1f} "
            f"{out['delta']:+.1f} [{low:+.1f}, {high:+.1f}] on {len(a)} of {len(base)} draws, {len(x)} patients",
            flush=True,
        )


if __name__ == "__main__":
    main()
