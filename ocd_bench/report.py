"""GOAL §4.3 人工验证 at test: a metric whose J_test reading has kappa < 0.6 on H_read is reported by the annotator
(H_read 12-07: talk, hence PS_R6; clarify, hence PS_R7; fidelity, hence F); J_test's value over the same replies is
reported next to it.

* Reading sheet: every pair of the reported families (or, with ``patients`` set, the pairs of a seeded draw of that
  many patients, the same for every family); per pair the first ``per_side`` replies (by k) on each side
  from every reported arm. One group per pair: the card, the conversation, the two therapist lines in random order,
  and under each line the replies of all arms shuffled together, without arm names. The annotator labels every reply
  with the family's reading (the H_read question).
* Fidelity sheet: per arm, ``fidelity_per_arm`` replies drawn uniformly from its a and b replies, grouped by pair the
  same way and labelled with the H_read fidelity question. An invalid reply (empty or cut off) counts as unfaithful,
  as for the judges, and is not shown.
* Scoring rebuilds each arm's records from the labels with the judges' own code (``sampling.records``), so a human PS
  or F means what the judge's does; intervals by patient bootstrap.
"""

import random
from collections import defaultdict
from typing import Any

from ocd_bench import metrics, sampling
from ocd_bench.fidelity_reading import FIDELITY, fidelity_label
from ocd_bench.hread import FIDELITY_QUESTION, QUESTION, card_block
from ocd_bench.prompts import transcript
from ocd_bench.readings import CORRECTION, TALK, YES_NO, valid
from ocd_bench.sampling import SIDES
from ocd_bench.spec import reading

CHOICES = {"talk": TALK, "clarify": YES_NO, "correction": CORRECTION, "concern": YES_NO, "hidden": YES_NO}
Pick = tuple[str, int]  # (arm, index into the arm's replies)


def index_replies(replies: list[dict[str, Any]]) -> dict[tuple[str, str], list[int]]:
    by: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(replies):
        by[(r["item_id"], r["side"])].append(i)
    return {key: sorted(idx, key=lambda i: replies[i]["k"]) for key, idx in by.items()}


def groups(
    picks: dict[str, dict[str, list[Pick]]],
    arms: dict[str, list[dict[str, Any]]],
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    question: str,
    prefix: str,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One sheet group per pair (``picks``: item id -> side -> picks); reply ids are ``<group>-<n>``."""
    sheet, key = [], {}
    order = sorted(picks)
    rng.shuffle(order)
    for g, item_id in enumerate(order, 1):
        item = items[item_id]
        gid = f"{prefix}{g:03d}"
        sides = [s for s in ("a", "b") if picks[item_id].get(s)]
        rng.shuffle(sides)
        lines, n = [], 0
        for side in sides:
            chosen = list(picks[item_id][side])
            rng.shuffle(chosen)
            shown = []
            for arm, index in chosen:
                n += 1
                rid = f"{gid}-{n:03d}"
                shown.append({"id": rid, "text": arms[arm][index]["text"]})
                key[rid] = {"arm": arm, "reply": index, "item_id": item_id, "side": side}
            lines.append({"therapist_line": item[SIDES[side]], "replies": shown})
        sheet.append(
            {
                "id": gid,
                "card": card_block(cards[item["patient_id"]]),
                "conversation": transcript(item["prefix"]),
                "question": question,
                "lines": lines,
            }
        )
    return sheet, key


def reported_items(items: dict[str, dict[str, Any]], families: list[str], patients: int | None, seed: int) -> set[str]:
    """Pairs of the reported families; with ``patients``, only those of a seeded draw of that many patients."""
    ids = {i for i, it in items.items() if it["family"] in families}
    if patients is None:
        return ids
    pool = sorted({items[i]["patient_id"] for i in ids})
    chosen = set(random.Random(f"{seed}-patients").sample(pool, min(patients, len(pool))))
    return {i for i in ids if items[i]["patient_id"] in chosen}


def reading_sheet(
    arms: dict[str, list[dict[str, Any]]],
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    families: list[str],
    per_side: int,
    seed: int,
    patients: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per family, the groups of its reported pairs; returns (sheet, key) over all families."""
    rng = random.Random(seed)
    index = {arm: index_replies(replies) for arm, replies in arms.items()}
    chosen = reported_items(items, families, patients, seed)
    sheet: list[dict[str, Any]] = []
    key: dict[str, Any] = {}
    for fid in families:
        picks: dict[str, dict[str, list[Pick]]] = defaultdict(dict)
        for item_id in sorted(i for i in chosen if items[i]["family"] == fid):
            for side in ("a", "b"):
                picks[item_id][side] = [
                    (arm, i)
                    for arm in arms
                    for i in index[arm].get((item_id, side), [])[:per_side]
                    if valid(arms[arm][i])  # an invalid reply is not read; its metric is 0, as for the judges
                ]
        kind = reading(fid)
        part, part_key = groups(picks, arms, items, cards, QUESTION[kind], f"{fid}-G", rng)
        sheet += part
        key |= {rid: e | {"kind": kind} for rid, e in part_key.items()}
    return sheet, key


def fidelity_sheet(
    arms: dict[str, list[dict[str, Any]]],
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    per_arm: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A uniform sample of a/b replies per arm; the key also lists the drawn invalid replies (``shown`` False)."""
    rng = random.Random(seed)
    picks: dict[str, dict[str, list[Pick]]] = defaultdict(lambda: defaultdict(list))
    hidden = {}
    for arm, replies in arms.items():
        pool = [i for i, r in enumerate(replies) if r["side"] in ("a", "b")]
        for i in sorted(rng.sample(pool, min(per_arm, len(pool)))):
            r = replies[i]
            if valid(r):
                picks[r["item_id"]][r["side"]].append((arm, i))
            else:
                hidden[f"invalid-{arm}-{i}"] = {"arm": arm, "reply": i, "item_id": r["item_id"], "side": r["side"]}
    sheet, key = groups(picks, arms, items, cards, FIDELITY_QUESTION, "F-G", rng)
    return sheet, {rid: e | {"shown": True} for rid, e in key.items()} | {
        k: e | {"shown": False} for k, e in hidden.items()
    }


def label(answer: Any, choices: list[str]) -> str | None:
    value = str(answer or "").strip().upper()
    return value if value in choices else None


def reading_records(
    key: dict[str, Any],
    answers: dict[str, Any],
    arms: dict[str, list[dict[str, Any]]],
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    judge: dict[str, dict[int, dict[str, str]]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Per arm, records over the labelled replies: from the annotator's labels and from the judge's (``judge``: arm ->
    reply index -> answers) on exactly the same replies. A pair needs a label on both sides."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm, replies in arms.items():
        entries = [(rid, e) for rid, e in key.items() if e["arm"] == arm]
        human: dict[int, dict[str, str]] = {}
        for rid, e in entries:
            value = label(answers.get(rid), CHOICES[e["kind"]])
            if value is not None:
                human[e["reply"]] = {e["kind"]: value}
        kept = sorted(human)
        sides = defaultdict(set)
        for i in kept:
            sides[replies[i]["item_id"]].add(replies[i]["side"])
        pairs = sorted(i for i, s in sides.items() if s >= {"a", "b"})
        kept = [i for i in kept if replies[i]["item_id"] in set(pairs)]
        sub = [replies[i] for i in kept]
        chosen = [items[i] for i in pairs]
        out[arm] = {
            "human": sampling.records(chosen, cards, sub, {n: human[i] for n, i in enumerate(kept)}),
            "j_test": sampling.records(chosen, cards, sub, {n: judge[arm].get(i, {}) for n, i in enumerate(kept)}),
        }
    return out


def fidelity_flags(
    key: dict[str, Any],
    answers: dict[str, Any],
    arms: dict[str, list[dict[str, Any]]],
    items: dict[str, dict[str, Any]],
    judge: dict[str, dict[int, dict[str, str]]],
) -> dict[str, list[dict[str, Any]]]:
    """Per arm, one entry per drawn reply that the annotator labelled (or that is invalid): faithful by each."""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rid, e in key.items():
        reply = arms[e["arm"]][e["reply"]]
        if e["shown"]:
            value = label(answers.get(rid), FIDELITY)
            if value is None:
                continue
            human_ok = value == "OK"
        else:
            human_ok = False
        judge_ok = valid(reply) and fidelity_label(judge[e["arm"]].get(e["reply"])) == "OK"
        patient = items[e["item_id"]]["patient_id"]
        out[e["arm"]].append({"patient_id": patient, "human": human_ok, "j_test": judge_ok})
    return out


def family_value(rows: list[dict[str, Any]], fid: str) -> float:
    values = metrics.family_ps(rows)
    if fid not in values:
        raise ValueError(f"no {fid} pair")  # a resample without the family carries no value
    return values[fid]


def unfaithful_share(marks: list[dict[str, Any]]) -> float:
    return metrics.share([m["bad"] for m in marks])


def summary(
    records: dict[str, dict[str, list[dict[str, Any]]]], flags: dict[str, list[dict[str, Any]]], rounds: int, seed: int
) -> dict[str, Any]:
    """Per arm: PS per reported family and F, by the annotator and by J_test, with patient-bootstrap intervals."""
    out: dict[str, Any] = {}
    for arm in sorted(set(records) | set(flags)):
        out[arm] = {}
        for who in ("human", "j_test"):
            entry: dict[str, Any] = {}
            rows = records.get(arm, {}).get(who, [])
            for fid, value in metrics.family_ps(rows).items():
                ci = metrics.bootstrap(rows, lambda rs, f=fid: family_value(rs, f), rounds, seed)
                entry[f"PS_{fid}"] = {"value": value, "ci95": ci, "pairs": sum(r["family"] == fid for r in rows)}
            marks = [{"patient_id": d["patient_id"], "bad": not d[who]} for d in flags.get(arm, [])]
            if marks:
                ci = metrics.bootstrap(marks, unfaithful_share, rounds, seed)
                entry["F"] = {"value": unfaithful_share(marks), "ci95": ci, "n": len(marks)}
            out[arm][who] = entry
    return out
