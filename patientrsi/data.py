"""Training examples: reference turns for SFT and Vanilla GRPO, and preference pairs for DPO."""

import random
from functools import partial

from ocd_bench import bench, sampling
from ocd_bench.prompts import patient_messages
from ocd_bench.store import cached, read_jsonl, write_jsonl

from .judge import Judge
from .protocol import CONFIG, POLICY, RUN, RUNS, SAMPLING, SEEDS, K, schedule
from .rewards import reaction

FOLDER = RUNS / RUN / "preferences"
CHUNK = 48


def references():
    """Every patient turn in the histories of the training cases, once, as {messages, text}."""
    cards, items = bench.load(CONFIG, "train")
    out, seen = [], set()
    for item in items:
        prefix = item["prefix"]
        for t in range(1, len(prefix)):
            key = (item["patient_id"], tuple(x["text"] for x in prefix[: t + 1]))
            if prefix[t]["speaker"] != "patient" or key in seen:
                continue
            seen.add(key)
            messages = patient_messages(cards[item["patient_id"]], prefix[: t - 1], prefix[t - 1]["text"], "standard")
            out.append(dict(messages=messages, text=prefix[t]["text"]))
    return out


def epochs(data, size, seed):
    """``size`` examples in a new random order on every pass over the data."""
    rng, order = random.Random(seed), []
    while len(order) < size:
        order += rng.sample(range(len(data)), len(data))
    return [data[i] for i in order[:size]]


def samples():
    """The untrained policy's 32,000 replies to the contrasts of the first seed, in chunks."""
    from .evaluate import Generator

    cards, pairs = schedule(SEEDS[0])
    base = Generator(0.5)
    for start in range(0, len(pairs), CHUNK):
        items = pairs[start : start + CHUNK]
        rows = sampling.patient_rows(items, cards, "standard", K, ("a", "b"), SEEDS[0])
        drawn = cached(
            FOLDER / f"sample-{start:04}.json",
            [POLICY, SAMPLING["train"], rows],
            lambda rows=rows: dict(replies=base.replies(rows, "train")),
        )
        yield cards, items, rows, drawn["replies"]


def pick(replies, scores):
    """The best and the worst of the K replies to one line by the reaction reward, or None if no reply is better."""
    options = [
        (scores[a] - scores[b], -a, -b)
        for a in range(K)
        for b in range(K)
        if scores[a] > scores[b] and replies[b]["finish"] == "stop" and replies[b]["text"]
    ]
    if not options:
        return None
    _, a, b = max(options)
    return replies[-a]["text"], replies[-b]["text"]


def preferences(gpu, fraction):
    """One pair per clinician line, chosen by the training judge."""
    out, drawn = [], list(samples())
    with Judge(CONFIG["judge"], gpu, fraction) as judge:
        for n, (cards, items, rows, replies) in enumerate(drawn):
            records = cached(
                FOLDER / f"read-{n * CHUNK:04}.json",
                [judge.name, judge.plan, replies],
                partial(judge.records, cards, items, replies),
            )
            scores = reaction(items, records, replies)
            for i in range(0, len(replies), K):
                if best := pick(replies[i : i + K], scores[i : i + K]):
                    out.append(dict(messages=rows[i]["messages"], chosen=best[0], rejected=best[1]))
            print(n * CHUNK, len(out), flush=True)
    write_jsonl(FOLDER / "pairs.jsonl", out)


def pairs():
    return read_jsonl(FOLDER / "pairs.jsonl")
