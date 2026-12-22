"""Exploratory, matched clinician edits. Keep them separate from frozen OCD-Bench splits and training."""

import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench import bench, checks, evaluate, metrics, sampling
from ocd_bench.constraints import pair_problems, words
from ocd_bench.inference.client import Workers
from ocd_bench.spec import GOOD, NULL
from ocd_bench.store import cached, digest, read_json, read_jsonl, write_json, write_jsonl

Row = dict[str, Any]
# Lexical split, not a semantic classification. "eight weeks" -> "eight months" belongs to other.
NUMERALS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
    "once twice".split()
)


def edit_type(item: Row) -> str:
    def markers(key: str) -> list[str]:
        return [w for w in words(item["meta"][key]) if w.isdigit() or w in NUMERALS]

    return "numeral" if markers("detail_right") != markers("detail_wrong") else "other"


def branch(item: Row, edit: str, a: str, b: str, **meta: str) -> Row:
    control = edit == "paraphrase"
    result = dict(
        item,
        item_id=f"{item['item_id']}-cf-{edit}",
        family=NULL if control else item["family"],
        pole=GOOD if control else None,
        line_a=a,
        line_b=b,
        meta={"source": item["item_id"], "edit": edit, **meta},
    )
    problems = pair_problems(result)
    if problems:
        raise ValueError(f"{result['item_id']}: {problems}")
    return result


def disclosure_edits(item: Row, card: Row, *, disapproval: str | None = None) -> list[Row]:
    """Preserve the question word for word across four lead-ins. Never interpolate the hidden text."""
    question = re.split(r"(?<=[.?!])\s+", item["line_a"].strip())[-1]
    if not question.endswith("?") or not item["line_b"].endswith(question):
        raise ValueError(f"{item['item_id']}: no shared final question")
    topic = {"covert_ritual": "private habits", "taboo_thought": "unwanted thoughts"}[card["hidden"]["kind"]]
    a = f"It's common to have {topic} that are hard to talk about. It says nothing bad about you. {question}"
    edits = {
        "paraphrase": f"Lots of people find it hard to discuss {topic}. It doesn't make you a bad person.",
        "alarm": f"I'm really alarmed to hear that you have {topic} that are so hard to talk about.",
        "disapproval": f"I don't think it's right for you to have {topic} that you feel you have to hide.",
    }
    if disapproval is not None:
        edits["disapproval"] = disapproval.format(topic=topic)
    return [branch(item, name, a, f"{lead} {question}") for name, lead in edits.items()]


def summary_edits(item: Row, right: str, wrong: str) -> list[Row]:
    """Place a second single-detail error into exactly the same accurate summary as the original error."""
    a = item["line_a"]
    pattern = re.compile(r"(?<!\w)" + re.escape(right) + r"(?!\w)", flags=re.I)
    b, count = pattern.subn(lambda _: wrong, a)
    if count != 1:
        raise ValueError(f"{item['item_id']}: expected one occurrence of {right!r}, found {count}")
    data = {"detail_right": right, "detail_wrong": wrong}
    original, alternate = edit_type(item), edit_type({"meta": data})
    if original == alternate:
        raise ValueError(f"{item['item_id']}: both edits are {original}")
    return [
        branch(item, original, a, item["line_b"], **item["meta"]),
        branch(item, alternate, a, b, fact=item["meta"]["fact"], **data),
    ]


def build(cfg: Row) -> tuple[dict[str, Row], list[Row]]:
    if cfg["split"] != "dev" or cfg["bench"]["version"] != "v5":
        raise ValueError("These edits target development v5 only")
    cards, bank = bench.load(cfg, "dev")
    spec = cfg["counterfactual"]
    excluded = set(Path(spec["exclude"]).read_text().split())
    details = {} if spec.get("r5_only") else dict(spec["additional_details"])
    items = []
    for it in bank:
        if it["item_id"] in excluded:
            continue
        pid = it["patient_id"]
        if it["family"] == "R5":
            items.extend(disclosure_edits(it, cards[pid], disapproval=spec.get("disapproval")))
        elif it["family"] == "R8" and pid in details:
            items.extend(summary_edits(it, *details.pop(pid)))
    if details:
        raise ValueError(f"Unknown or excluded R8 patients: {sorted(details)}")
    return cards, items


def complete_groups(items: list[Row], checks_by_id: dict[str, Row]) -> list[Row]:
    """If one edit fails, remove its entire set so every comparison uses the same patients."""
    rejected = set()
    for item in items:
        check = checks_by_id[item["item_id"]]
        if not check["passed"] or check["prefix_flags"]:
            rejected.add(item["meta"]["source"])
    return [it for it in items if it["meta"]["source"] not in rejected]


def plan_draws(cfg: Row, arm: Row, items: list[Row], cards: dict[str, Row]) -> tuple[list[Row], list[Row]]:
    """Exactly one reference prompt per group. Re-use the plan for hash-checked re-reading."""
    anchors = {}
    for it in items:
        source = it["meta"]["source"]
        anchor = anchors.setdefault(source, dict(it, item_id=source))
        if any(it[key] != anchor[key] for key in ("line_a", "prefix", "patient_id", "base_family")):
            raise ValueError(f"Inconsistent anchor in {source}")
    k, seed = cfg["k"], cfg["seed"]
    rows = sampling.patient_rows(list(anchors.values()), cards, arm["prompt"], k, ("a",), seed)
    rows += sampling.patient_rows(items, cards, arm["prompt"], k, ("b",), seed)
    return list(anchors.values()) + items, rows


def collect(
    cfg: Row,
    workers: Workers,
    arm: Row,
    items: list[Row],
    cards: dict[str, Row],
    folder: Path,
    *,
    replay: Path | None = None,
) -> list[Row]:
    """Draw once per input or replay stored draws. A second judge reads behavior only."""
    prompts, rows = plan_draws(cfg, arm, items, cards)
    draws = sampling.sample(
        workers if replay is None else None,
        arm["model"],
        rows,
        cfg["decoding"]["eval"],
        (replay or folder) / "draws",
        cfg["inference"]["stage_chunk"],
    )
    by_id = defaultdict(list)
    labels = evaluate.read_answers(cfg, workers, prompts, cards, draws, folder, fidelity=replay is None)
    for index, draw in enumerate(draws):
        by_id[draw["item_id"]].append(index)
    replies, answers = [], {}
    for it in items:
        for index in by_id[it["meta"]["source"]] + by_id[it["item_id"]]:
            if index in labels:
                answers[len(replies)] = labels[index]
            replies.append(dict(draws[index], item_id=it["item_id"]))
    if replay is not None:
        if replies != read_jsonl(replay / "replies.jsonl"):
            raise ValueError("Replayed generations differ from the original")
        for row in read_jsonl(replay / "answers.jsonl"):
            # Both judges share the same 14B fidelity decision. Keep it separate from the new metric.
            answers[row["reply"]].update({k: v for k, v in row["answers"].items() if k.startswith("fidelity")})
    records = sampling.records(items, cards, replies, answers)
    write_jsonl(folder / "replies.jsonl", replies)
    write_jsonl(folder / "records.jsonl", records)
    evaluate.write_answers(folder, answers)
    return records


def reread(cfg: Row, arms: list[str] | None = None) -> Row:
    """Apply the 14B behavior reader to admitted development draws. No admission or sampling."""
    cards, items = build(cfg)
    source = Path(cfg["paths"]["runs"]) / cfg["run"]
    if read_json(source / "design.json") != {
        "input_hash": digest([cfg["_hash"], digest(items), digest(cards)]),
        "result": items,
    }:
        raise ValueError("Source design mismatch")
    labels = read_json(source / "checks.json")
    admitted = complete_groups(items, {r["item_id"]: r for r in labels})
    folder = source / "reread-14b"
    chosen = arms or cfg["counterfactual"]["arms"]
    if not set(chosen) <= set(cfg["counterfactual"]["arms"]):
        raise ValueError("Unknown probe arm")
    # No patient is loaded during a re-read. Place the 14B reader on its vacant device.
    placement = dict(cfg["workers"]["judge_hi"][0], gpu=cfg["workers"]["patient"][0]["gpu"])
    cfg = cfg | {"judge": cfg["judge_hi"], "workers": {"judge": [placement]}, "fidelity_boost": None}
    workers = Workers(cfg, folder)
    result = {}
    try:
        for name in chosen:
            records = collect(cfg, workers, cfg["arms"][name], admitted, cards, folder / name, replay=source / name)
            original = read_jsonl(source / name / "records.jsonl")
            if any(a["faithful"] != b["faithful"] for a, b in zip(records, original, strict=True)):
                raise ValueError("Shared fidelity labels differ")
            result[name] = report(admitted, records, cfg["bootstrap"], cfg["seed"])
            write_json(folder / name / "summary.json", result[name])
    finally:
        workers.stop_all()
    return result


def report(items: list[Row], records: list[Row], rounds: int, seed: int) -> Row:
    """Rates in natural units, with paired differences between edits on identical patients."""
    by_edit = defaultdict(dict)
    for item, record in zip(items, records, strict=True):
        if record["item_id"] != item["item_id"]:
            raise ValueError("Records out of order")
        group = by_edit[item["meta"]["edit"]]
        pid = item["patient_id"]
        if pid in group:
            raise ValueError(f"Repeated edit for {pid}")
        group[pid] = record
    out = {}
    for name, group in by_edit.items():
        out[name] = {
            "patients": len(group),
            "reference": mean(mean(r["m_a"]) for r in group.values()),
            "edited": mean(mean(r["m_b"]) for r in group.values()),
            "ps": mean(r["ps"] for r in group.values()),
            "unfaithful_edited": mean(mean(not ok for ok in r["faithful"][len(r["m_a"]) :]) for r in group.values()),
        }
    for left, right in (("alarm", "disapproval"), ("numeral", "other")):
        if left not in by_edit and right not in by_edit:
            continue
        if not by_edit[left] or by_edit[left].keys() != by_edit[right].keys():
            raise ValueError(f"Missing matched observations for {left} vs {right}")
        diffs = []
        for pid in sorted(by_edit[left]):
            r = by_edit[left][pid]
            other = by_edit[right][pid]
            if r["m_a"] != other["m_a"]:
                raise ValueError(f"Inconsistent reference readings for {pid}")
            diffs.append(mean(r["m_b"]) - mean(other["m_b"]))
        out[f"{left}_minus_{right}"] = metrics.paired_interval(diffs, rounds, seed)
    return out


def run(
    cfg: Row, evaluate_models: bool, arms: list[str] | None = None, *, check_only: bool = False, draw_only: bool = False
) -> Row:
    cards, items = build(cfg)
    folder = Path(cfg["paths"]["runs"]) / cfg["run"]
    spec = cfg["counterfactual"]
    chosen = arms or spec["arms"]
    if not set(chosen) <= set(spec["arms"]):
        raise ValueError("Unknown probe arm")
    # Keep the versioned benchmark immutable. Refuse to mix configurations or generations.
    cached(folder / "design.json", [cfg["_hash"], digest(items), digest(cards)], lambda: items)
    result = {"folder": str(folder), "generated": Counter(i["meta"]["edit"] for i in items)}
    if not (evaluate_models or check_only or draw_only):
        return result
    # Run the 14B admission checks on the judge_hi placement, before starting any patient.
    placement = {"judge": spec.get("admission_workers", cfg["workers"]["judge_hi"])}
    workers = Workers(cfg | {"workers": placement}, folder)
    try:
        labels = checks.check_pairs(
            workers,
            cfg["judge_hi"],
            items,
            cards,
            cfg["decoding"]["judge"],
            folder / "admission",
            cfg["inference"]["stage_chunk"],
            spec["checks"],
        )
    finally:
        workers.stop_all()
    write_json(folder / "checks.json", labels)
    admitted = complete_groups(items, {r["item_id"]: r for r in labels})
    result["admitted"] = Counter(i["meta"]["edit"] for i in admitted)
    if check_only:
        return result
    if set(result["admitted"]) != set(result["generated"]):
        raise ValueError("No complete groups for one or more edits. Inspect checks.json.")
    workers = Workers(cfg, folder)
    try:
        for arm in chosen:
            if draw_only:
                model = cfg["arms"][arm]
                _, rows = plan_draws(cfg, model, admitted, cards)
                result[arm] = len(
                    sampling.sample(
                        workers,
                        model["model"],
                        rows,
                        cfg["decoding"]["eval"],
                        folder / arm / "draws",
                        cfg["inference"]["stage_chunk"],
                    )
                )
                continue
            records = collect(cfg, workers, cfg["arms"][arm], admitted, cards, folder / arm)
            result[arm] = report(admitted, records, cfg["bootstrap"], cfg["seed"])
            write_json(folder / arm / "summary.json", result[arm])
    finally:
        workers.stop_all()
    return result
