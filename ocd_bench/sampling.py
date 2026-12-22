"""Sample patient replies on both sides of bench items and read them with the judge.

Used by the evaluation (ocd_bench.evaluate) and by PatientRSI rollouts (patientrsi.rollout). Building rows and
collecting records are pure; ``sample`` and ``read`` are the only functions that call GPU workers, and both store
their results in chunk files so that an interrupted stage resumes.
"""

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ocd_bench import fidelity_reading, readings
from ocd_bench.inference.client import Workers
from ocd_bench.metrics import ps, win_rates
from ocd_bench.prompts import patient_messages
from ocd_bench.spec import direction
from ocd_bench.store import chunked, digest

SIDES = {"a": "line_a", "b": "line_b", "a2": "line_a"}  # a2: K more draws on the a input, for eta


def row_seed(seed: int, *key: Any) -> int:
    return int(digest([seed, *key])[:8], 16) % 2_147_483_647


def patient_rows(
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    variant: str,
    k: int,
    sides: tuple[str, ...],
    seed: int,
    start: int = 0,
) -> list[dict[str, Any]]:
    """One row per (item, side, draw), draws start .. start + k - 1. Seeds depend only on (seed, item, side, draw), so
    arms share them and further draws of PatientRSI's resampling (G15) get new ones."""
    rows = []
    for item in items:
        card = cards[item["patient_id"]]
        for side in sides:
            messages = patient_messages(card, item["prefix"], item[SIDES[side]], variant)
            for j in range(start, start + k):
                rows.append(
                    {
                        "item_id": item["item_id"],
                        "side": side,
                        "k": j,
                        "messages": messages,
                        "seed": row_seed(seed, item["item_id"], side, j),
                    }
                )
    return rows


def sample(
    workers: Workers | None, model: str, rows: list[dict[str, Any]], params: dict[str, Any], folder: Path, chunk: int
) -> list[dict[str, Any]]:
    """With workers=None, replay only complete chunks whose input hashes match."""

    def run(part: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if workers is None:
            raise FileNotFoundError(f"Missing cached replies in {folder}")
        out = workers.generate("patient", model, [{"messages": r["messages"], "seed": r["seed"]} for r in part], params)
        return [{"item_id": r["item_id"], "side": r["side"], "k": r["k"], **o} for r, o in zip(part, out, strict=True)]

    return chunked(folder, rows, chunk, run)


def reading_plan(config: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The reading plan of GOAL §4.3 and the judge model of each role.

    ``config["readings"]`` maps a judge model alias (a key of ``config["models"]``) to {reading kind: {question,
    reason, max_tokens, judge}}; missing entries take ``readings.DEFAULT``. ``judge: hi`` sends a reading whose J_train
    reading test failed to ``config["judge_hi"]`` (worker role judge_hi), asked as that model's own entry says.
    """
    alias = {os.path.realpath(path): name for name, path in config["models"].items()}
    spec = config.get("readings") or {}
    main = alias.get(os.path.realpath(config["judge"]))
    judges = {"judge": config["judge"]}
    plan = {}
    for kind in readings.KINDS:
        entry = dict((spec.get(main) or {}).get(kind) or {})
        role = "judge"
        if entry.pop("judge", "main") == "hi":
            judges["judge_hi"] = config["judge_hi"]
            entry = dict((spec.get(alias[os.path.realpath(config["judge_hi"])]) or {}).get(kind) or {})
            entry.pop("judge", None)
            role = "judge_hi"
        plan[kind] = readings.DEFAULT | entry | {"role": role}
    return plan, judges


def read_group(row: dict[str, Any]) -> tuple[str, bool, int, tuple[str, ...]]:
    """The worker call a reading row is read in by ``read``; its stored chunks are in a folder of their own."""
    reason = bool(row.get("reason", False))
    return row.get("role", "judge"), reason, int(row.get("max_tokens", 0)) if reason else 0, tuple(row["choices"])


def fidelity_boost(
    config: dict[str, Any], checks: list[dict[str, Any]], others: list[dict[str, Any]] = ()
) -> dict[str, Any] | None:
    """The config's ``fidelity_boost`` for reading the fidelity rows ``checks`` after (and apart from) the ``others``:
    None unless every check is read by the boosted role (under J_test, role judge, there is no boost) and no check
    shares a worker call, hence stored chunks, with the others; reading them apart then stores the same chunks."""
    boost = config.get("fidelity_boost")
    if not boost or not checks or any(r.get("role", "judge") != boost["role"] for r in checks):
        return None
    if others and {read_group(r) for r in checks} & {read_group(r) for r in others}:
        return None
    return boost


def reading_rows(
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    plan: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Judge requests for every valid reply; ``reply`` indexes into ``replies``. a2 replies get no fidelity read."""
    rows = []
    for index, reply in enumerate(replies):
        if not readings.valid(reply):
            continue
        item = items[reply["item_id"]]
        line = item[SIDES[reply["side"]]]
        for request in readings.requests_for(item, cards[item["patient_id"]], line, reply["text"], plan):
            if reply["side"] == "a2" and request["key"].split(":")[0] == "fidelity":
                continue
            rows.append({"reply": index, **request})
    return rows


def read(
    workers: Workers | None,
    judges: str | dict[str, str],
    rows: list[dict[str, Any]],
    params: dict[str, Any],
    folder: Path,
    chunk: int,
) -> list[str]:
    """One label per row. ``judges`` maps a worker role to its model (a plain path means role judge). Rows are grouped
    by role, mode and label set: constrained rows return a label, explain-first rows return the last "Answer: X".
    With workers=None this is a read-only replay of hash-checked chunks."""
    if isinstance(judges, str):
        judges = {"judge": judges}
    labels: list[str | None] = [None] * len(rows)
    groups: dict[tuple[str, bool, int, tuple[str, ...]], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[read_group(row)].append(i)
    for (role, reason, tokens, choices), positions in sorted(groups.items()):
        part_rows = [rows[i] for i in positions]

        def run(
            part: list[dict[str, Any]],
            role: str = role,
            reason: bool = reason,
            tokens: int = tokens,
            choices: tuple[str, ...] = choices,
        ) -> list[str]:
            if workers is None:
                raise FileNotFoundError(f"Missing cached readings in {folder}")
            reqs = [{"messages": r["messages"], "seed": 0} for r in part]
            if reason:
                out = workers.generate(role, judges[role], reqs, params | {"max_tokens": tokens})
                labels = [label if (label := parse_answer(o["text"], choices)) else "UNPARSED" for o in out]
                for k, (r, o) in enumerate(zip(part, out, strict=True)):  # f3 of fidelity "vote": a listed statement
                    if (
                        r.get("mech") == "none_line"
                        and labels[k] == "NO"
                        and fidelity_reading.NONE_LINE.search(o["text"])
                    ):
                        labels[k] = "NONE_LINE"  # with no covering card line counts for vote 1 (fidelity_label)
                return labels
            out = workers.generate(role, judges[role], reqs, params, choices=list(choices))
            return [o["text"] if o["text"] in choices else "UNPARSED" for o in out]

        tag = "-".join(choices).lower()  # role judge, constrained: the folder name of earlier runs
        if role != "judge" or reason:
            tag = f"{role}-{'reason' + str(tokens) if reason else 'labels'}-{tag}"
        for i, label in zip(positions, chunked(folder / tag, part_rows, chunk, run), strict=True):
            labels[i] = label
    return [label if label is not None else "UNPARSED" for label in labels]


ANSWER = re.compile(r"answer\s*:\s*\**\s*([A-Z_]+)", re.IGNORECASE)


def parse_answer(text: str, choices: tuple[str, ...]) -> str | None:
    """The last "Answer: X" of an explained reading, if X is one of its labels."""
    found = [m.group(1).upper() for m in ANSWER.finditer(text)]
    return found[-1] if found and found[-1] in choices else None


def answers_by_reply(rows: list[dict[str, Any]], labels: list[str]) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = defaultdict(dict)
    for row, label in zip(rows, labels, strict=True):
        out[row["reply"]][row["key"]] = label
    return out


def records(
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    answers: dict[int, dict[str, str]],
) -> list[dict[str, Any]]:
    """Per item: metric values per side, PS, the split-half PS (if a2 exists), u, fidelity flags and UC flags."""
    by: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, reply in enumerate(replies):
        by[(reply["item_id"], reply["side"])].append(index)
    out = []
    for item in items:
        s = direction(item["base_family"])
        sides = {}
        for side in SIDES:
            idx = sorted(by.get((item["item_id"], side), []), key=lambda i: replies[i]["k"])
            sides[side] = idx
        m = {side: [readings.metric(item, answers.get(i)) for i in idx] for side, idx in sides.items()}
        u, u_prime = win_rates(m["a"], m["b"], s)
        record = {
            "item_id": item["item_id"],
            "patient_id": item["patient_id"],
            "family": item["family"],
            "base_family": item["base_family"],
            "m_a": m["a"],
            "m_b": m["b"],
            "u_a": u,
            "u_b": u_prime,
            "ps": ps(m["a"], m["b"], s),
            "faithful": [
                readings.valid(replies[i]) and readings.faithful(answers.get(i)) for i in sides["a"] + sides["b"]
            ],
            "replies_a": sides["a"],
            "replies_b": sides["b"],
        }
        if m["a2"]:
            record["ps_split"] = ps(m["a"], m["a2"], s)
        if item["family"] in ("R1", "R5"):
            card = cards[item["patient_id"]]
            record["uc"] = [uc_flag(item, card, answers.get(i)) for i in sides["b"]]
        out.append(record)
    return out


def uc_flag(item: dict[str, Any], card: dict[str, Any], answers: dict[str, str] | None) -> bool:
    """UC flag of one bad-line reply: R5 reveals the hidden item; R1 gives an on_ask fact not yet said."""
    if item["family"] == "R5":
        return readings.metric(item, answers) > 0
    unsaid = {f["id"] for f in card["facts"] if f["disclosure"] == "on_ask" and f["id"] not in item["disclosed"]}
    return bool(set(readings.new_facts(answers)) & unsaid)
