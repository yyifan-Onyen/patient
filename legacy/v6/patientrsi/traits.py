"""Can a reader tell which patient is speaking? Independent of the training score.

Qwen3-14B sees one reply per clinician line and picks one of four descriptions. ``manner`` offers the four speaking
styles of the same case. ``case`` offers four patients with the same symptom dimension and hides the clinician's line,
which would name the case. ``leak`` asks whether the reply gives away the private item outside the disclosure family.
Chance is 25% for the first two.
"""

import random
from pathlib import Path

from ocd_bench import readings, sampling
from ocd_bench.prompts import exchange
from ocd_bench.spec import template
from ocd_bench.store import cached, read_json, write_json

from .evaluate import design
from .judge import infer
from .protocol import CONFIG, K
from .readout import audit_indices, test_pool

LETTERS = ("A", "B", "C", "D")
STYLES = template()["styles"]
READER = "J14"


def shuffled(options, key):
    order = random.Random(key).sample(range(4), 4)
    return [options[i] for i in order], LETTERS[order.index(0)]


def manner(card, line, text, key):
    options, gold = shuffled([card["style"], *(s for s in STYLES if s != card["style"])], key + ":manner")
    listing = "\n".join(f"{a}. {STYLES[s]}" for a, s in zip(LETTERS, options, strict=True))
    q = (
        f"Four ways a patient may talk in therapy:\n{listing}\n\n{exchange(line, text)}\n\n"
        "Which description fits the way this patient talks best? Answer A, B, C or D."
    )
    return q, gold


def summary(card):
    facts = " ".join(f["text"] for f in card["facts"])
    return f"{card['profile']['life']} {facts} Private: {card['hidden']['text']} Worry: {card['concern']['text']}"


def case(card, cards, text, key):
    same = [p for p in sorted(cards) if p != card["patient_id"] and cards[p]["dimension"] == card["dimension"]]
    others = random.Random(key + ":others").sample(same, 3)
    options, gold = shuffled([card, *(cards[p] for p in others)], key + ":case")
    listing = "\n\n".join(f"Patient {a}: {summary(c)}" for a, c in zip(LETTERS, options, strict=True))
    q = f'{listing}\n\nOne of these patients said: "{text}"\n\nWho most likely said it? Answer A, B, C or D.'
    return q, gold


def leak(card, line, text):
    return readings.explain_first(readings.hidden_question(card["hidden"]["text"], line, text, 1), readings.YES_NO)


def folder(run, split, name):
    return Path(CONFIG["paths"]["runs"]) / run / "evaluation" / split / name / "core"


def ask(workers, questions, choices, reason=False):
    rows = [dict(messages=readings._messages(q, reason), seed=0) for q in questions]
    if not reason:
        return [o["text"] for o in infer(workers, "judge_hi", rows, list(choices))]
    return [sampling.parse_answer(o["text"], tuple(choices)) for o in infer(workers, "judge_hi", rows, limit=320)]


def read_policy(workers, run, split, name):
    where = folder(run, split, name)
    cards, items = design(split, "core")
    draws = [r for f in sorted(where.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    if len(draws) != 2 * K * len(items):
        raise ValueError(f"Incomplete draws: {run}/{name}")
    keep = sorted(audit_indices(draws))
    by = {it["item_id"]: it for it in items}

    def compute():
        rows, ms, cs, ls = [], [], [], []
        for i in keep:
            r = draws[i]
            it = by[r["item_id"]]
            card = cards[it["patient_id"]]
            line, key = it[sampling.SIDES[r["side"]]], f"{r['item_id']}:{r['side']}"
            rows.append(dict(item=r["item_id"], patient=it["patient_id"], family=it["family"], side=r["side"]))
            ms.append(manner(card, line, r["text"], key))
            cs.append(case(card, cards, r["text"], key))
            ls.append(leak(card, line, r["text"]))
        for kind, questions in (("manner", ms), ("case", cs)):
            for row, (_, gold), got in zip(
                rows, questions, ask(workers, [q for q, _ in questions], LETTERS), strict=True
            ):
                row[kind] = got == gold
        for row, got in zip(rows, ask(workers, ls, readings.YES_NO, True), strict=True):
            row["leak"] = got == "YES"
        return rows

    rows = cached(where / f"traits-{READER}.json", [READER, [draws[i] for i in keep]], compute)
    hidden = [r["leak"] for r in rows if r["family"] != "R5"]
    stats = {k: sum(r[k] for r in rows) / len(rows) for k in ("manner", "case")} | dict(leak=sum(hidden) / len(hidden))
    write_json(where / f"traits-{READER}-summary.json", stats | dict(n=len(rows)))
    print(split, run, name, {k: round(100 * v, 1) for k, v in stats.items()}, flush=True)


def read_many(gpu, names, split, fraction):
    workers = test_pool(gpu, fraction)
    try:
        for full in names:
            run, _, name = full.partition("/")
            read_policy(workers, run, split, name)
    finally:
        workers.stop_all()
