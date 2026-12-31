"""Surface habits of the four manners: the most repeated phrase, and curly instead of straight apostrophes.

The identity reward compares likelihoods, so it can also learn marks of a manner that a reader would not notice. The
classifier never sees the form of an apostrophe. The judge does, so ``straight`` lets it recognize the speaker again
after all apostrophes have been made straight.

    MODULE=analysis.surface bash scripts/patient.sh 4b 6 main-4b/base main-4b/identity-20261207
"""

import argparse
import os
from collections import Counter, defaultdict
from functools import cache
from statistics import mean

from ocd_bench.store import cached, read_json
from patientrsi.evaluate import SEEDS, STYLES, audited, design, load_replies, recognize, store
from patientrsi.judge import Judge
from patientrsi.protocol import CONFIG

from .words import words

LENGTH = 5


def phrases(text):
    seen = words(text)
    return {" ".join(seen[i : i + LENGTH]) for i in range(len(seen) - LENGTH + 1)}


def common(texts):
    """The phrase that most texts contain, and the share of texts with it."""
    phrase, n = Counter(p for t in texts for p in phrases(t)).most_common(1)[0]
    return phrase, n / len(texts)


@cache
def by_turn(policy, split="test"):
    """(practice, side) -> the most repeated phrase after these clinician turns and the share of replies with it."""
    texts = defaultdict(list)
    for seed in SEEDS:
        _, items, replies = load_replies(split, policy, seed)
        family = {it["item_id"]: it["family"] for it in items}
        for r in replies:
            texts[family[r["item_id"]], r["side"]].append(r["text"])
    return {turn: common(t) for turn, t in texts.items()}


@cache
def habits(policy, split="test"):
    """Manner -> its most repeated phrase, the share of replies with it, and the share of curly apostrophes."""
    texts, out = defaultdict(list), {}
    for seed in SEEDS:
        cards, items, replies = load_replies(split, policy, seed)
        style = {it["item_id"]: cards[it["patient_id"]]["style"] for it in items}
        for r in replies:
            texts[style[r["item_id"]]].append(r["text"])
    for manner in STYLES:
        phrase, share = common(texts[manner])
        curly, straight = (sum(t.count(mark) for t in texts[manner]) for mark in "’'")
        out[manner] = dict(phrase=phrase, share=share, curly=curly / (curly + straight))
    return out


def path(policy, seed, judge, split="test"):
    return store(split, policy, seed) / f"straight-{judge}.json"


def straight(policy, seed, judge, split="test"):
    cards, items = design(split)
    replies = [r | dict(text=r["text"].replace("’", "'")) for r in load_replies(split, policy, seed)[2]]
    picked = audited(replies)
    key = [judge.name, judge.plan, [replies[i]["text"] for i in picked]]
    return cached(path(policy, seed, judge.name), key, lambda: recognize(judge, cards, items, replies, picked))


def manner(policy, judge, split="test"):
    """Manner on replies with straight apostrophes, over the evaluation seeds."""
    return mean(r["manner"] for seed in SEEDS for r in read_json(path(policy, seed, judge, split))["result"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+")
    p.add_argument("--fraction", type=float, default=0.6)
    args = p.parse_args()
    for policy in args.policies:
        for name, h in habits(policy).items():
            print(f"{policy} {name:10s} curly {100 * h['curly']:5.1f}  {100 * h['share']:5.1f}  {h['phrase']}")
    with Judge(CONFIG["test_judge"], os.environ["CUDA_VISIBLE_DEVICES"], args.fraction) as judge:
        for policy in args.policies:
            for seed in SEEDS:
                straight(policy, seed, judge)
            print(policy, "Manner with straight apostrophes", round(100 * manner(policy, judge.name), 1), flush=True)


if __name__ == "__main__":
    main()
