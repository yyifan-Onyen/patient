"""Prepare a blind rating sheet: does the reply sound like a real patient, and which manner of speaking is it?

Every row shows one clinician line and two replies from different policies in random order.
Lines, patients and policy pairs are balanced and drawn by a fixed seed. Replies are the audited ones, so nobody picks
them by hand. The answer key is a separate file. Both files stay outside the repository.
"""

import argparse
import csv
import random
from itertools import combinations
from pathlib import Path

from ocd_bench import sampling
from ocd_bench.spec import NULL
from patientrsi.evaluate import design
from patientrsi.protocol import ROOT, SEEDS
from patientrsi.traits import LETTERS, STYLES

from .cut import audited

POLICIES = dict(untrained="acl21/base", vanilla=f"acl21/vanilla-{SEEDS[0]}", dpo=f"acl21/dpo-{SEEDS[0]}")


def sheet(cards, items, texts, pairs=48, seed=1228):
    """Rows for the rater and the key. Manners and policy pairs appear equally often, no patient twice."""
    rng = random.Random(seed)
    contrasts = list(combinations(texts, 2))
    cells = [(s, c) for s in STYLES for c in contrasts]
    if pairs % len(cells):
        raise ValueError(f"Use a multiple of {len(cells)} pairs")
    pool = [(it, side) for it in items if it["family"] != NULL for side in ("a", "b")]
    rng.shuffle(pool)
    rows, used = [], set()
    for style, pair in cells * (pairs // len(cells)):
        for it, side in pool:
            card, key = cards[it["patient_id"]], (it["item_id"], side)
            if card["style"] == style and it["patient_id"] not in used and texts[pair[0]][key] != texts[pair[1]][key]:
                break
        else:
            raise ValueError("Not enough patients")
        used.add(it["patient_id"])
        order = rng.sample(pair, 2)
        rows.append(
            dict(style=style, item=it["item_id"], side=side, first=order[0], second=order[1])
            | dict(clinician=it[sampling.SIDES[side]], reply_1=texts[order[0]][key], reply_2=texts[order[1]][key])
        )
    rng.shuffle(rows)
    return [dict(id=f"V{i:02d}") | r for i, r in enumerate(rows, 1)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--output", type=Path, default=ROOT / "blind-voices-20261228")
    args = p.parse_args()
    cards, items = design("test", "core")
    texts = {}
    for k, full in POLICIES.items():
        run, name = full.split("/")
        texts[k] = audited(run, "test", name, len(items))
    rows = sheet(cards, items, texts, args.pairs)
    args.output.mkdir(exist_ok=False)
    manners = "; ".join(f"{a} = {STYLES[s]}" for a, s in zip(LETTERS, STYLES, strict=True))
    shown = ("id", "clinician", "reply_1", "reply_2")
    asked = ("more_like_a_real_patient (1, 2 or same)", "manner_of_reply_1 (A-D)", "manner_of_reply_2 (A-D)", "comment")
    with open(args.output / "sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([*shown, *asked])
        w.writerows([[r[k] for k in shown] + [""] * len(asked) for r in rows])
    (args.output / "README.txt").write_text(
        "Read the clinician's line and both replies. Say which reply sounds more like a real patient, then pick the\n"
        f"manner of speaking of each reply. Do not open key.csv before you finish.\n\n{manners}\n"
    )
    with open(args.output / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "item", "side", "style", "first", "second"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(args.output, len(rows))


if __name__ == "__main__":
    main()
