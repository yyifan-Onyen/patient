"""How often does a reply open with Yes or No, per reaction and clinician line?

A fixed opening can carry a reaction without any voice, so we count it for every policy and seed. Side ``a`` is the line
that follows good practice.

    $OCD_PY -m analysis.openings cross-8b/base cross-8b/vanilla-20261207 --split test
"""

import argparse
import re
from collections import Counter, defaultdict

from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.traits import folder


def opening(text):
    word = re.match(r"\W*(\w+)", text)
    return word.group(1).lower() if word and word.group(1).lower() in ("yes", "no") else None


def shares(replies, family):
    """Share of replies that open with Yes and with No, for each reaction and side."""
    seen, total = defaultdict(Counter), Counter()
    for r in replies:
        key = family[r["item_id"]], r["side"]
        total[key] += 1
        seen[key][opening(r["text"])] += 1
    return {k: {w: seen[k][w] / n for w in ("yes", "no")} for k, n in total.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    args = p.parse_args()
    family = {it["item_id"]: it["family"] for it in design(args.split, "core")[1]}
    for full in args.names:
        run, _, name = full.partition("/")
        files = sorted(folder(run, args.split, name).glob("sample-*.json"))
        replies = [r for f in files for r in read_json(f)["result"]["replies"]]
        got = shares(replies, family)
        either = sum(opening(r["text"]) is not None for r in replies) / len(replies)
        cells = [
            f"{f}{s} {100 * got[f, s]['yes']:3.0f}/{100 * got[f, s]['no']:3.0f}" for f in FAMILIES for s in ("a", "b")
        ]
        print(f"{args.split} {full:32s} any {100 * either:4.1f} | yes/no " + "  ".join(cells))


if __name__ == "__main__":
    main()
