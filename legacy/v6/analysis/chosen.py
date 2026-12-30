"""SFT on the untrained patient's own replies that earn the full reward: the reward of Vanilla GRPO without RL.

The untrained 4B patient drew eight replies to each clinician line of the first training schedule, 32,000 in all, and
the training reader read them (patientrsi.prepare, for DPO). We keep the replies with a reward of 1. A policy that
matches them is the untrained patient who draws again until the reply is right. It only reweights replies, so by
Proposition 1 of the paper it keeps their margin between manners, without any KL penalty.

Every epoch shows each line with at least one such reply once, with one of them picked at random, so that easy lines do
not count more. Budget, optimizer and adapter are those of the SFT baseline. The seeds share the replies, like DPO.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.chosen train 20261207

A second round repeats this with the replies that the policy of the first round gives to the second training schedule.
It starts from the untrained model again, so that only the replies carry over (Singh et al., 2024).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.chosen due 20261207  # exit code 3: no second round
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=7 $OCD_PY -m analysis.chosen draw 20261207
    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.chosen read 20261207     # needs the training reader
    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.chosen train 20261207 --round 2
"""

import argparse
import random

from ocd_bench import sampling
from ocd_bench.prompts import patient_messages
from ocd_bench.store import cached, read_json
from patientrsi import train
from patientrsi.online import credit
from patientrsi.protocol import CONFIG, ROOT, SEEDS, TRAIN, K, schedule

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


def drawn(seed):
    """Folder with the replies of the first round's policy."""
    return ROOT / f"{KIND}-{seed}" / "again"


def draw(seed):
    """Eight replies of the first round's policy to each clinician line of the second schedule, as in GRPO."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    from patientrsi import evaluate

    name, folder = f"{KIND}-{seed}", drawn(seed)
    cards, pairs = schedule(SEEDS[1])
    engine, source = evaluate.Generator(0.35), evaluate.location(name)
    lora = LoRARequest(name, 1, str(source))
    for start in range(0, len(pairs), STEP):
        rows = sampling.patient_rows(pairs[start : start + STEP], cards, "standard", K, ("a", "b"), seed)

        def compute(rows=rows):
            prompts = [evaluate.render(engine.tok, r["messages"]) for r in rows]
            params = [SamplingParams(**TRAIN, seed=r["seed"]) for r in rows]
            outs = [o.outputs[0] for o in engine.engine.generate(prompts, params, lora_request=lora, use_tqdm=False)]
            keep = lambda t: "" if any(m in t for m in evaluate.THINK_MARKERS) else t.strip()  # noqa: E731
            return dict(
                replies=[
                    {k: r[k] for k in ("item_id", "side", "k", "seed")}
                    | dict(text=keep(o.text), finish=o.finish_reason, tokens=len(o.token_ids))
                    for r, o in zip(rows, outs, strict=True)
                ]
            )

        cached(folder / f"sample-{start:04}.json", [name, evaluate.identity(name), TRAIN, rows], compute)
        print("drawn", start, flush=True)


def read(seed):
    """The training reader grades these replies."""
    from patientrsi.judge import annotate

    folder, (cards, pairs) = drawn(seed), schedule(SEEDS[1])
    for start in range(0, len(pairs), STEP):
        items = pairs[start : start + STEP]
        replies = read_json(folder / f"sample-{start:04}.json")["result"]["replies"]

        def compute(items=items, replies=replies):
            return dict(records=sampling.records(items, cards, replies, annotate(cards, items, replies)))

        cached(folder / f"checked-{start:04}.json", replies, compute)
        print("read", start, flush=True)


def corpus(folder=RUNS / OLD / "preferences", plan=SEEDS[0]):
    """One row per clinician line that got at least one such reply, and the number of all lines."""
    cards, pairs = schedule(plan)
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


def due(seed):
    """The rule of the second round: the first one kept the voice and missed the bound on DA (docs, 29 Dec, 17:05)."""
    from .tradeoff import FLOOR
    from .verdict import read as reading

    got = reading(ROOT.name, f"{KIND}-{seed}", "4B")
    print({k: got[k] for k in ("DA", "manner", "lost")})
    return not got["lost"] and 100 * got["DA"] < FLOOR[0]


def order(counts, size, seed):
    """(line, reply) pairs: epochs over all lines in random order, each time with a random reply of the line."""
    rng, out = random.Random(seed), []
    while len(out) < size:
        out += [(i, rng.randrange(counts[i])) for i in rng.sample(range(len(counts)), len(counts))]
    return out[:size]


def examples(tokenizer, method, seed, size, smoke, again=False):
    """Stands in for ``train.offline_data``."""
    rows, lines = corpus(drawn(seed), SEEDS[1]) if again else corpus()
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
    p.add_argument("stage", choices=("due", "draw", "read", "train"))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--round", type=int, choices=(1, 2), default=1)
    p.add_argument("--micro", type=int, default=4)
    args = p.parse_args(argv)
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml")
    if args.stage == "due":
        raise SystemExit(0 if due(args.seed) else 3)
    if args.stage != "train":
        return dict(draw=draw, read=read)[args.stage](args.seed)
    again = args.round == 2
    name = f"{KIND}{'2' if again else ''}-{args.seed}"
    recipe = dict(data="replies of the untrained patient with a reward of 1", source=f"{OLD}/preferences")
    if again:
        recipe = dict(data="replies of the first round with a reward of 1", source=f"{KIND}-{args.seed}/again")
    cached(ROOT / name / "recipe.json", recipe, lambda: recipe)
    train.offline_data = lambda *rest: examples(*rest, again=again)
    train.train("sft", args.seed, micro=args.micro, tag=name)


if __name__ == "__main__":
    main()
