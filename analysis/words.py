"""Can the words of a clinician turn alone name its side? Multinomial naive Bayes on the training contrasts.

It sees one development turn without the practice, the history or the reply. The null pairs give a second wording of
every turn. Add-one smoothing, equal priors, no features for unseen words, and a tie counts as half correct.

    bash scripts/run.sh analysis.words
"""

import re
from collections import Counter
from math import log
from statistics import mean

from ocd_bench.spec import FAMILIES, NULL
from patientrsi.evaluate import design
from patientrsi.protocol import SEED, schedule

SIDE = {"good": "a", "bad": "b"}


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def main():
    pairs = {it["item_id"]: it for it in schedule(SEED)[1] if it["family"] != NULL}.values()
    seen = {side: Counter(w for it in pairs for w in words(it[f"line_{side}"])) for side in "ab"}
    vocabulary = len(seen["a"] | seen["b"])
    size = {side: seen[side].total() + vocabulary for side in "ab"}

    def correct(text, side):
        known = [w for w in words(text) if w in seen["a"] or w in seen["b"]]
        a, b = (sum(log((seen[s][w] + 1) / size[s]) for w in known) for s in "ab")
        return 0.5 if a == b else float((a > b) == (side == "a"))

    items = design("dev")[1]
    turns = dict(
        original=[(it["family"], it[f"line_{s}"], s) for it in items if it["family"] != NULL for s in "ab"],
        reworded=[(it["base_family"], it["line_b"], SIDE[it["pole"]]) for it in items if it["family"] == NULL],
    )
    print(len(pairs), "training contrasts")
    for name, rows in turns.items():
        by = {f: mean(correct(t, s) for g, t, s in rows if f in (None, g)) for f in (None, *FAMILIES)}
        print(name, len(rows), " ".join(f"{f or 'all'} {100 * v:.1f}" for f, v in by.items()))


if __name__ == "__main__":
    main()
