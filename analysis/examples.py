"""Print what the four manners of speaking say to the same clinician turn, to choose the quotes of Figure 1.

The replies are those of analysis.information, two per manner, sampled at temperature 1.

    bash scripts/run.sh analysis.examples reaction-4b/reaction-20261207 reaction-4b/merged-20261207 --practice R7
"""

import argparse
from collections import defaultdict

from ocd_bench.store import read_json
from patientrsi.evaluate import design

from .information import path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+")
    p.add_argument("--practice", default="R7")
    p.add_argument("--side", choices=("a", "b"), default="b")
    args = p.parse_args()
    lines = {it["item_id"]: it["line_" + args.side] for it in design("dev")[1] if it["family"] == args.practice}
    said = defaultdict(lambda: defaultdict(list))
    for policy in args.policies:
        for r in read_json(path(policy, "trained"))["result"]:
            if r["item"] in lines and r["side"] == args.side:
                said[r["item"]][policy, r["manner"]].append(r["text"].strip())
    for item, found in said.items():
        print(f"\n== {item}: {lines[item]}")
        for (policy, manner), texts in found.items():
            print(f"{policy.rsplit('/', 1)[1]:20s} {manner:10s} " + " || ".join(texts))


if __name__ == "__main__":
    main()
