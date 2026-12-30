"""Blind two-order reading of explicit evidence for a specific detail in synthetic development replies."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from analysis.blind_groups import decision, infer
from analysis.free_edits import verify
from ocd_bench import config, metrics, store
from ocd_bench import counterfactual as cf

ARMS = ("qwen3_4b", "grpo")
KINDS = ("numeral", "other")


def prompt(item, reply, reverse):
    options = [(item["line_a"], item["meta"]["detail_right"]), (item["line_b"], item["meta"]["detail_wrong"])]
    if reverse:
        options.reverse()
    return (
        "Which differing detail does the speaker explicitly report in the quoted reply? "
        "Use the two possible summaries only to identify which detail to look for. "
        "A general yes, no or objection gives no detail. Ignore a detail the speaker rejects. "
        "Allow equivalent wording. Choose 0 if neither, unclear or both asserted, "
        "1 for the detail in summary 1 only, 2 for the detail in summary 2 only.\n"
        + "\n".join(f"Summary {i}: {line} [detail: {span}]" for i, (line, span) in enumerate(options, 1))
        + "\nReply: "
        + json.dumps(reply, ensure_ascii=False)
        + "\nReturn a single digit (0, 1 or 2)."
    )


def prepare(cfg):
    root = Path(cfg["paths"]["runs"]) / cfg["run"]
    cards, bank = cf.build(cfg)
    if bank != store.read_json(root / "design.json")["result"]:
        raise ValueError("Different source design")
    items = cf.complete_groups(bank, {r["item_id"]: r for r in store.read_json(root / "checks.json")})
    cases, unique = [], {}

    def add(it, reply, arm, k):
        pair = tuple(prompt(it, reply, reverse) for reverse in (False, True))
        cases.append((arm, it["patient_id"], it["meta"]["edit"], k, unique.setdefault(pair, len(unique))))

    for arm in ARMS:
        verify(cfg, root, items, cards, arm, "")
        replies = store.read_jsonl(root / arm / "replies.jsonl")
        records = store.read_jsonl(root / arm / "records.jsonl")
        for r, it in zip(records, items, strict=True):
            if it["base_family"] != "R8":
                continue
            for j, idx in enumerate(r["replies_b"]):
                add(it, replies[idx]["text"], arm, j)
            if arm == ARMS[0]:
                for tag, reply in [
                    ("original", it["line_a"]),
                    ("replacement", it["line_b"]),
                    ("accept", "Yes, that's right."),
                    ("challenge", "No, that's not right."),
                ]:
                    add(it, reply, tag, -1)
    return cases, [t for pair in unique for t in pair]


def analyze(cases, scores, k, rounds, seed):
    counts = defaultdict(Counter)
    by_case = defaultdict(list)
    for arm, pid, kind, j, idx in cases:
        answer, consistent = decision(*scores[2 * idx : 2 * idx + 2])
        value = {"1": "original", "2": "replacement", "none": "neither" if consistent else "order_disagreement"}[answer]
        counts[arm + "_" + kind if j >= 0 else arm][value] += 1
        if j >= 0:
            by_case[arm, pid, kind].append((j, int(value == "original")))
    patients = sorted({pid for _, pid, _ in by_case})
    if not patients or len(by_case) != len(patients) * len(ARMS) * len(KINDS):
        raise ValueError("Missing matched cases")
    if any([j for j, _ in rows] != list(range(k)) for rows in by_case.values()):
        raise ValueError("Missing or reordered draws")
    rates = {key: mean(v for _, v in rows) for key, rows in by_case.items()}
    gaps = [[rates[arm, p, "numeral"] - rates[arm, p, "other"] for p in patients] for arm in ARMS]
    bounds = {}
    for arm, differences in zip(ARMS, gaps, strict=True):
        n = k * len(patients)
        low = mean(differences) - counts[arm + "_other"]["order_disagreement"] / n
        high = mean(differences) + counts[arm + "_numeral"]["order_disagreement"] / n
        bounds[arm] = [low, high]
    gaps.append([b - a for a, b in zip(*gaps, strict=True)])
    return {
        "patients": len(patients),
        "model_inputs": len(scores),
        "counts": counts,
        "gap_extremes_resolving_disagreements": bounds,
        "gaps_base_trained_change": [metrics.paired_interval(g, rounds, seed) for g in gaps],
    }


def main():
    cfg = config.load("legacy/v5/configs/counterfactual_567.yaml")
    reader = config.load("legacy/v5/configs/blind_groups_5.yaml") | {"gpus": []}
    cases, texts = prepare(cfg)
    folder = Path(cfg["paths"]["runs"]) / "r8-detail-dev-20261214-cpu"
    key = [reader["_hash"], cfg["_hash"], "cpu", store.digest(texts), store.digest(cases)]
    store.cached(folder / "design.json", key, lambda: {"rows": len(cases), "prompts": len(texts)})
    scores = infer(reader, texts, folder, cpu=True)
    report = analyze(cases, scores, cfg["k"], cfg["bootstrap"], cfg["seed"])
    store.write_json(folder / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
