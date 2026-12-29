"""SFT on the untrained patient's own replies that earn the full reward: the reward of Vanilla GRPO without RL.

The untrained 4B patient drew eight replies to each clinician line of the first training schedule, 32,000 in all, and
the training reader read them (patientrsi.prepare, for DPO). We keep the replies with a reward of 1. A policy that
matches them is the untrained patient who draws again until the reply is right. It only reweights replies, so by
Proposition 1 of the paper it keeps their margin between manners, without any KL penalty.

Every epoch shows each line with at least one such reply once, with one of them picked at random, so that easy lines do
not count more. Budget, optimizer and adapter are those of the SFT baseline. The seeds share the replies, like DPO.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.chosen 20261207
"""

import argparse
import random

from ocd_bench.prompts import patient_messages
from ocd_bench.store import cached, read_json
from patientrsi import train
from patientrsi.online import credit
from patientrsi.protocol import CONFIG, ROOT, SEEDS, K, schedule

from .cross import OLD, RUNS

KIND = "chosen"
STEP = 48  # contrasts per stored file


def full(item, record, replies):
    """Side -> texts of the replies with a reward of 1, in the order in which they were drawn."""
    score = credit("vanilla", item, record, replies)
    out = {}
    for offset, side in ((0, "a"), (K, "b")):
        rows = [replies[j] for j in record[f"replies_{side}"]]
        out[side] = [r["text"] for r, s in zip(rows, score[offset : offset + K], strict=True) if s == 1 and r["text"]]
    return out


def corpus(folder=RUNS / OLD / "preferences"):
    """One row per clinician line that got at least one such reply, and the number of all lines."""
    cards, pairs = schedule(SEEDS[0])
    rows, lines = [], 0
    for start in range(0, len(pairs), STEP):
        replies = read_json(folder / f"sample-{start:04}.json")["result"]["replies"]
        records = read_json(folder / f"checked-{start:04}.json")["result"]["records"]
        for item, record in zip(pairs[start : start + STEP], records, strict=True):
            for side, texts in full(item, record, replies).items():
                lines += 1
                if texts:
                    messages = patient_messages(
                        cards[item["patient_id"]], item["prefix"], item[f"line_{side}"], "standard"
                    )
                    rows.append(dict(item=item["item_id"], side=side, messages=messages, texts=texts))
    return rows, lines


def order(counts, size, seed):
    """(line, reply) pairs: epochs over all lines in random order, each time with a random reply of the line."""
    rng, out = random.Random(seed), []
    while len(out) < size:
        out += [(i, rng.randrange(counts[i])) for i in rng.sample(range(len(counts)), len(counts))]
    return out[:size]


def examples(tokenizer, method, seed, size, smoke):
    """Stands in for ``train.offline_data``."""
    rows, lines = corpus()
    counts = [len(r["texts"]) for r in rows]
    print("Lines", lines, "with a full reward", len(rows), "replies", sum(counts))
    prompts = [tokenizer.encode(train.render(tokenizer, r["messages"]), add_special_tokens=False) for r in rows]
    out = []
    for i, k in order(counts, size, seed):
        x, y = prompts[i], [*tokenizer.encode(rows[i]["texts"][k], add_special_tokens=False), tokenizer.eos_token_id]
        out.append({"input_ids": x + y, "labels": [-100] * len(x) + y})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml")
    name = f"{KIND}-{args.seed}" + ("-smoke" if args.smoke else "")
    recipe = dict(data="replies of the untrained patient with a reward of 1", source=f"{OLD}/preferences")
    cached(ROOT / name / "recipe.json", recipe, lambda: recipe)
    train.offline_data = examples
    train.train("sft", args.seed, smoke=args.smoke, micro=args.micro, tag=name)


if __name__ == "__main__":
    main()
