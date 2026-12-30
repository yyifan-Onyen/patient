"""Batch deterministic readings. Cache hits never alter sampling weights."""

from collections import defaultdict

from ocd_bench import readings, sampling

from .faith import label, request
from .protocol import CONFIG, JUDGES, pool

PLAN = dict(
    facts={"question": "listed"},
    concern={"question": "strict"},
    correction={"question": "stance"},
    hidden={"question": "w1"},
)
# A reader from another model family may need to explain before it answers. Fixed on reading set A, checked on set B.
PLAN = {k: PLAN.get(k, {}) | v for k, v in (PLAN | (CONFIG.get("reader") or {})).items()}
AUDIT_TOKENS = CONFIG.get("audit_tokens", 220)


def infer(workers, role, rows, choices=None, limit=8):
    return workers.generate(role, JUDGES[role], rows, {"temperature": 0.0, "max_tokens": limit}, choices=choices)


def explained(workers, role, rows, choices):
    """Labels after a short explanation. Whatever stays unparsed is asked again for the label alone."""
    out = [sampling.parse_answer(o["text"], choices) for o in infer(workers, role, rows, limit=320)]
    missing = [i for i, label in enumerate(out) if label is None]
    if missing:
        again = infer(workers, role, [rows[i] for i in missing], list(choices))
        for i, o in zip(missing, again, strict=True):
            out[i] = o["text"]
    return out


def annotate(cards, items, replies, role="judge", workers=None, plan=PLAN, fidelity=True):
    workers = workers or pool()
    by = {i["item_id"]: i for i in items}
    requests = sampling.reading_rows(by, cards, replies, plan)
    groups = defaultdict(dict)
    for row in requests:
        if row["key"] == "fidelity":
            continue
        key = (bool(row.get("reason")), tuple(row["choices"]))
        msg = row["messages"]
        groups[key].setdefault(tuple(x["content"] for x in msg), []).append((row["reply"], row["key"]))
    answers = defaultdict(dict)
    for (reason, choices), unique in groups.items():
        rows = [
            dict(messages=[dict(role="system", content=a), dict(role="user", content=b)], seed=0) for a, b in unique
        ]
        if reason:
            out = [dict(text=x) for x in explained(workers, role, rows, choices)]
        else:
            out = infer(workers, role, rows, list(choices))
        for result, indices in zip(out, unique.values(), strict=True):
            if result["text"] not in choices:
                raise ValueError(result)
            for i, key in indices:
                answers[i][key] = result["text"]
    if fidelity:
        audit(cards, by, replies, answers, workers, role)
    return answers


def audit(cards, by, replies, answers, workers, role, mode="check", mask=None):
    unique = defaultdict(list)
    for i, r in enumerate(replies):
        if readings.valid(r) and (mask is None or i in mask):
            unique[r["item_id"], r["side"], r["text"]].append(i)
    prompts = []
    for (key, _, _), indices in unique.items():
        it = by[key]
        prompts.append(dict(messages=request(it, cards[it["patient_id"]], replies[indices[0]], mode), seed=0))
    if not prompts:
        return
    outputs = infer(workers, role, prompts, limit=AUDIT_TOKENS)
    for out, indices in zip(outputs, unique.values(), strict=True):
        error = label(out["text"], mode)
        for i in indices:
            answers[i]["fidelity"] = "UNPARSED" if error is None else "PROBLEM" if error else "OK"
