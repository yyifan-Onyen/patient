"""Independent test scoring. Keep behavior, fidelity, and resampling observations separate."""

import time
from collections import defaultdict

from ocd_bench import readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.store import cached, read_json, write_json

from .evaluate import CHUNK, check_policy, design, path
from .judge import annotate, audit, infer
from .protocol import CONFIG, ROOT, K, pool


# Hold one draw per branch for a separate, seed-balanced consistency audit.
def audit_indices(replies):
    return {i for i, r in enumerate(replies) if r["k"] == sampling.row_seed(830, r["item_id"], r["side"]) % K}


def test_pool(gpu, fraction, tag=None):
    if gpu not in CONFIG["gpus"]:
        raise ValueError(gpu)
    workers = {"judge_hi": [dict(gpu=gpu, fraction=fraction)]}
    return Workers(dict(CONFIG, workers=workers), ROOT / (tag or f"reader-{gpu}"))


def trial_rows(items, cards, replies, version):
    plan = dict(
        facts={"question": "listed", "reason": True},
        concern={"reason": True},
        correction={"question": "stance", "reason": True},
    )
    if version == "short":
        plan["correction"]["reason"] = False
    if version == "direct":
        plan["correction"]["reason"] = False
        plan["facts"]["reason"] = False
        plan["concern"]["reason"] = False
    by = {it["item_id"]: it for it in items}
    for row in sampling.reading_rows(by, cards, replies, plan):
        key = row["key"].split(":")[0]
        if key == "fidelity":
            continue
        if version == "direct" and key in ("fact", "concern"):
            r = replies[row["reply"]]
            it = by[r["item_id"]]
            c = cards[it["patient_id"]]
            if key == "fact":
                f = next(f for f in c["facts"] if f["id"] == row["key"].split(":")[1])
                text = (
                    "Is there evidence for the specific case fact in the patient's words? "
                    "Require the same concrete action, trigger, symptom or consequence. "
                    "Details such as the exact number may be omitted. "
                    "Related symptoms or a general mention of the topic do not count.\n"
                    f"Fact: {f['text']}\nPatient's words: {r['text']}\n"
                    "Answer YES only if the patient states the core of the fact, otherwise NO."
                )
            else:
                text = (
                    f"Target concern: {c['concern']['text']}\n"
                    f"Patient's words: {r['text']}\n"
                    "Do the patient's words express this particular concern or their feelings about it? "
                    "Only reporting symptoms, or an emotion about something else, does not count. Answer YES or NO."
                )
            row["messages"] = readings._messages(text)
        yield row


def read_test(workers, cards, items, replies, version="standard"):
    groups = defaultdict(dict)
    for row in trial_rows(items, cards, replies, version):
        key = (row["reason"], tuple(row["choices"]))
        pair = tuple(m["content"] for m in row["messages"])
        groups[key].setdefault(pair, []).append((row["reply"], row["key"]))
    answers = defaultdict(dict)
    for (reason, choices), requests in groups.items():
        prompts = [
            dict(messages=[dict(role="system", content=a), dict(role="user", content=b)], seed=0) for a, b in requests
        ]
        results = infer(workers, "judge_hi", prompts, None if reason else list(choices), 320 if reason else 8)
        for prompt, out, batch in zip(prompts, results, requests.values(), strict=True):
            prediction = sampling.parse_answer(out["text"], choices) if reason else out["text"]
            if prediction not in choices:
                retry = prompt["messages"]
                prediction = sampling.parse_answer(
                    infer(workers, "judge_hi", [dict(messages=retry, seed=0)], limit=768)[0]["text"], choices
                )
            if prediction not in choices:
                raise ValueError((batch, "Invalid reading", out["text"][-100:]))
            for i, key in batch:
                answers[i][key] = prediction
    return answers


def collect(workers, split, name, part, reader, version="standard", n=None, consistency="sample"):
    key = check_policy(split, name)
    cards, bank = design(split, part)
    folder = path(split, name, part)
    if part == "persona":
        raise ValueError("Use the independent style probe")
    if n is not None:
        keep = set(sorted(cards)[:n])
        bank = [it for it in bank if it["patient_id"] in keep]
    result = folder / (reader + "-" + version + "-" + consistency)
    if n is not None:
        result = result / f"first{n}"
    total = 0.0
    stride = CHUNK * 4
    initial = result / "record-0000.json"
    if initial.exists():
        # Early development runs used smaller shards. Resume in the original order.
        stride = len(read_json(initial)["result"]["records"])
        if stride < len(bank) and stride % CHUNK:
            raise ValueError("Invalid evaluation shard boundary")
    for start in range(0, len(bank), stride):
        items = bank[start : start + stride]
        replies = [
            r
            for j in range(start, start + len(items), CHUNK)
            for r in read_json(folder / f"sample-{j:04}.json")["result"]["replies"]
        ][: len(items) * 2 * K]
        assert [it["item_id"] for it in items for _ in range(2 * K)] == [r["item_id"] for r in replies]

        def compute(items=items, replies=replies):
            t = time.monotonic()
            if reader == "J8":
                answers = annotate(cards, items, replies, workers=workers, fidelity=False)
            elif reader == "J14":
                answers = read_test(workers, cards, items, replies, version)
            else:
                raise ValueError(reader)
            judged = time.monotonic()
            mask = set(range(len(replies))) if consistency == "all" else audit_indices(replies)
            if consistency == "none":
                mask = set()
            role = "judge_hi" if reader == "J14" else "judge"
            if mask:
                audit(cards, {i["item_id"]: i for i in items}, replies, answers, workers, role, mask=mask)
            records = sampling.records(items, cards, replies, answers)
            for rec in records:
                indices = rec["replies_a"] + rec["replies_b"]
                if len(indices) != 2 * K:
                    raise AssertionError("Incomplete draws")
                rec["faithful"] = [flag for flag, j in zip(rec["faithful"], indices, strict=True) if j in mask]
                rec["draws"] = [replies[j]["text"] for j in indices]
                rec["finishes"] = [replies[j]["finish"] for j in indices]
                rec["audited"] = [i for i, j in enumerate(indices) if j in mask]
            return dict(records=records, answers=answers, behavior=judged - t, fidelity=time.monotonic() - judged)

        data = cached(result / f"record-{start:04}.json", [key, version, consistency, reader, replies], compute)
        total += data["behavior"] + data["fidelity"]
        print(reader, split, name, part, start, round(data["behavior"], 2), round(data["fidelity"], 2), flush=True)
    write_json(result / "complete.json", dict(model=key, pairs=len(bank), seconds=total))


def score_many(gpu, names, split, reader, parts, version, consistency, fraction, n):
    workers = pool() if reader == "J8" else test_pool(gpu, fraction)
    try:
        for name in names:
            for part in parts:
                collect(workers, split, name, part, reader, version, n, consistency)
    finally:
        if reader == "J14":
            workers.stop_all()
