"""How fixed are the openings of a policy's replies, per reaction and clinician line?

A fixed opening can carry a reaction without any voice, so we count it for every policy and seed: how often a reply
opens with Yes or No, and how often with the most common first three words of its reaction and side. The second number
finds other phrases too, such as "I'm not sure". Side ``a`` is the line that follows good practice.

    $OCD_PY -m analysis.openings cross-8b/base cross-8b/vanilla-20261207 --split test
"""

import argparse
import json
import re
from collections import Counter, defaultdict

from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.protocol import ROOT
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


def common(replies, family, words=3):
    """The most common first words of each reaction and side, with their share."""
    seen = defaultdict(Counter)
    for r in replies:
        seen[family[r["item_id"]], r["side"]][" ".join(re.findall(r"[a-z']+", plain(r["text"]))[:words])] += 1
    return {k: (c.most_common(1)[0][0], c.most_common(1)[0][1] / c.total()) for k, c in seen.items()}


def plain(text):
    return text.lower().replace("’", "'")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--show", action="store_true", help="print the four most fixed openings")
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
        top = {k: v for k, v in common(replies, family).items() if k[0] in FAMILIES}
        fixed = sum(share for _, share in top.values()) / len(top)
        print(
            f"{args.split} {full:32s} yes/no {100 * either:4.1f} most common {100 * fixed:4.1f} | " + "  ".join(cells)
        )
        kept = dict(yes_no=100 * either, common=100 * fixed)
        (ROOT / "classifier" / f"{args.split}-openings-{full.replace('/', '-')}.json").write_text(json.dumps(kept))
        if args.show:
            for k, (words, share) in sorted(top.items(), key=lambda x: -x[1][1])[:4]:
                print(f"    {''.join(k)} {100 * share:3.0f}% {words!r}")


if __name__ == "__main__":
    main()
