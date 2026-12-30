"""Offline samples from the frozen base only. No training prerequisite."""

import time

from ocd_bench import sampling
from ocd_bench.store import cached, write_json

from .protocol import BASE, ROOT, SEEDS, TRAIN, K, pool, schedule


def draw():
    cards, pairs = schedule(SEEDS[0])
    workers = pool()
    folder = ROOT / "preferences"
    for start in range(0, len(pairs), 48):
        items = pairs[start : start + 48]
        rows = sampling.patient_rows(items, cards, "standard", K, ("a", "b"), SEEDS[0])

        def generate(rows=rows):
            t = time.monotonic()
            out = workers.generate("patient", BASE, [dict(messages=r["messages"], seed=r["seed"]) for r in rows], TRAIN)
            replies = [{key: r[key] for key in ("item_id", "side", "k")} | o for r, o in zip(rows, out, strict=True)]
            return dict(replies=replies, duration=time.monotonic() - t)

        data = cached(folder / f"sample-{start:04}.json", [BASE, TRAIN, rows], generate)
        print(start, len(rows), data["duration"], sum(r["tokens"] for r in data["replies"]))
    workers.stop("patient")
    write_json(folder / "drawn.json", dict(pairs=len(pairs), seed=SEEDS[0]))


def preferences():
    from ocd_bench.prompts import patient_messages
    from ocd_bench.store import read_json, write_jsonl

    from .judge import annotate
    from .online import credit

    cards, pairs = schedule(SEEDS[0])
    folder = ROOT / "preferences"
    prefs = []
    for start in range(0, len(pairs), 48):
        items = pairs[start : start + 48]
        file = folder / f"sample-{start:04}.json"
        while not file.exists():
            time.sleep(2)
        replies = read_json(file)["result"]["replies"]

        def label(items=items, replies=replies):
            t = time.monotonic()
            answers = annotate(cards, items, replies)
            return dict(
                records=sampling.records(items, cards, replies, answers), duration=time.monotonic() - t, answers=answers
            )

        data = cached(folder / f"checked-{start:04}.json", replies, label)
        for it, rec in zip(items, data["records"], strict=True):
            score = credit("paired", it, rec, replies)
            for offset, side in [(0, "a"), (K, "b")]:
                indices = rec["replies_" + side]
                assert len(indices) == K
                values = score[offset : offset + K]
                options = [
                    (a, b)
                    for a in range(K)
                    for b in range(K)
                    if values[a] > values[b]
                    and rec["faithful"][offset + a]
                    and replies[indices[b]]["finish"] == "stop"
                    and replies[indices[b]]["text"]
                    and replies[indices[b]]["text"] != replies[indices[a]]["text"]
                ]
                if options:
                    best, worst = max(options, key=lambda p: values[p[0]] - values[p[1]])
                    msgs = patient_messages(cards[it["patient_id"]], it["prefix"], it["line_" + side], "standard")
                    prefs.append(
                        dict(
                            messages=msgs,
                            chosen=replies[indices[best]]["text"],
                            rejected=replies[indices[worst]]["text"],
                            item=it["item_id"],
                            side=side,
                        )
                    )
        print(start, len(prefs), data["duration"])
        if start == 0:
            write_jsonl(folder / "checked-pilot.jsonl", prefs)
    write_jsonl(folder / "pairs.jsonl", prefs)
