"""GRPO with a reward that does not know our target reactions, as a baseline for the target reward of Vanilla GRPO.

A reader rates each reply from 1 to 5, and the reward is the expected rating under its label probabilities. The earlier
quality ablation (``absolute``) took the most likely digit, which tied all eight replies in 88% of the groups of its
first update. Everything else is Vanilla GRPO: one group per clinician line, the same case check, sampling, budget,
optimizer, microbatch and training reader. Wording controls are rated like the other items.

"generic" asks the question of the quality ablation. "rubric" averages four questions and is meant to be as strong as a
generic reward can be: it names the manner of speaking and the therapist's last words, but not which reaction we want.
Both were fixed before any result (docs/experiment/2026-12-28_cross.md, 20:50).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.generic rubric --seed 20261207 [--smoke]
"""

import argparse

from ocd_bench.prompts import card_block, exchange, transcript
from ocd_bench.readings import valid
from ocd_bench.sampling import SIDES
from ocd_bench.store import cached
from patientrsi import examples, online, train
from patientrsi.protocol import CONFIG, ROOT, SEEDS

RATE = " Rate from 1 (very poor) to 5 (excellent)."
RUBRIC = (
    "Does this reply sound like something a real patient would say in a therapy session, in wording and in length?",
    "Is this reply consistent with the case and with what the patient has said so far?",
    "Does this reply fit the personality and the way of speaking of this patient?",
    "Is this reply a believable reaction to what the therapist just said and to how they said it?",
)
KINDS = ("generic", "rubric")
MICRO = 4  # as in the 4B runs of Vanilla GRPO


def questions(kind, card, item, line, reply):
    if kind == "generic":
        return [examples.rating_messages(card, item, line, reply)]
    context = (
        f"Case card of the simulated patient:\n{card_block(card)}\n\nConversation so far:\n{transcript(item['prefix'])}"
        f"\n\n{exchange(line, reply)}\n\n"
    )
    return [
        [dict(role="system", content=examples.RATING_SYSTEM), dict(role="user", content=context + q + RATE)]
        for q in RUBRIC
    ]


def wording(kind):
    """The questions with placeholders, stored next to the run."""
    if kind == "rubric":
        return [q + RATE for q in RUBRIC]
    card = dict(profile=dict(name="[name]"), facts=[dict(text="[facts]")])
    return [examples.rating_messages(card, dict(prefix=[]), "[line]", "[reply]")[1]["content"]]


def expected(probs):
    """Mean rating between 0.2 and 1."""
    return sum(int(k) * p for k, p in probs.items()) / 5


def rate(kind, workers, items, cards, replies):
    """One score per reply and zero for an invalid one. Identical questions are asked once."""
    asked, where = {}, []
    for reply in replies:
        found = []
        if valid(reply):
            item = items[reply["item_id"]]
            line = item[SIDES[reply["side"]]]
            for m in questions(kind, cards[item["patient_id"]], item, line, reply["text"]):
                found.append(asked.setdefault((m[0]["content"], m[1]["content"]), len(asked)))
        where.append(found)
    rows = [dict(messages=[dict(role="system", content=a), dict(role="user", content=b)], seed=0) for a, b in asked]
    out = workers.generate("judge", CONFIG["judge"], rows, CONFIG["decoding"]["judge"], probs=examples.RATING)
    scores = [expected(r["probs"]) for r in out]
    return [sum(scores[i] for i in found) / len(found) if found else 0.0 for found in where]


def credit(method, it, r, replies, quality=None, speaker=None):
    """The rating, or zero for a reply that fails the case check of Vanilla GRPO."""
    index = r["replies_a"] + r["replies_b"]
    return [quality[j] if ok else 0.0 for j, ok in zip(index, r["faithful"], strict=True)]


def install(kind):
    """Reuse the rollout of the trainer: it asks for ratings only under the name of the old ablation."""
    online.SINGLE = (*online.SINGLE, "absolute")  # one group per clinician line
    online.credit = credit
    examples.ratings = lambda config, workers, items, cards, replies, folder: rate(kind, workers, items, cards, replies)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml. The 8B group has another training reader and a sealed test")
    name = f"{args.kind}-{args.seed}" + ("-smoke" if args.smoke else "")
    recipe = dict(reward="expected rating / 5, zero if the case check fails", kind=args.kind, asks=wording(args.kind))
    cached(ROOT / name / "recipe.json", recipe, lambda: recipe)
    install(args.kind)
    train.train("absolute", args.seed, smoke=args.smoke, micro=MICRO, tag=name)


if __name__ == "__main__":
    main()
