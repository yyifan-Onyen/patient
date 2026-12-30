"""Two one-word errors in the same summary. Judge readings and literal word reuse are separate outcomes."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analysis.free_edits import contrasts, verify
from ocd_bench import config, store
from ocd_bench import counterfactual as cf
from ocd_bench.constraints import words


def substitutions(pair):
    """Require different positions, with both from/to words numerical or both nonnumerical."""
    if set(pair) != {"numeral", "other"} or pair["numeral"]["line_a"] != pair["other"]["line_a"]:
        raise ValueError("Expected both edits to the same summary")
    result = {}
    positions = set()
    for kind, item in pair.items():
        a, b = words(item["line_a"]), words(item["line_b"])
        if len(a) != len(b):
            return None
        changed = [i for i, token in enumerate(a) if token != b[i]]
        if len(changed) != 1 or changed[0] in positions:
            return None
        index = changed[0]
        positions.add(index)
        if any((w.isdigit() or w in cf.NUMERALS) != (kind == "numeral") for w in (a[index], b[index])):
            return None
        result[kind] = (a[index], b[index])
    return result


def analyze(cfg):
    root = Path(cfg["paths"]["runs"]) / cfg["run"]
    cards, bank = cf.build(cfg)
    if bank != store.read_json(root / "design.json")["result"]:
        raise ValueError("Source changed")
    items = cf.complete_groups(bank, {r["item_id"]: r for r in store.read_json(root / "checks.json")})
    groups = defaultdict(dict)
    for it in items:
        if it["base_family"] == "R8":
            groups[it["patient_id"]][it["meta"]["edit"]] = it
    chosen = {pid: changes for pid, pair in groups.items() if (changes := substitutions(pair))}
    report = {"eligible": len(groups), "selected": len(chosen), "cohort": store.digest(sorted(chosen))}
    arms = ("qwen3_4b", "grpo")
    for view, reader in (("primary", ""), ("secondary", "reread-14b")):
        samples = []
        for arm in arms:
            rates, _ = verify(cfg, root, items, cards, arm, reader)
            samples.append({pid: rates["R8"][pid] for pid in chosen})
        report[view] = contrasts("R8", *samples, cfg["bootstrap"], cfg["seed"])
    report["word_use"] = {}
    for arm in arms:
        rows = store.read_jsonl(root / arm / "replies.jsonl")
        records = {r["item_id"]: r for r in store.read_jsonl(root / arm / "records.jsonl")}
        counts = {}
        for kind in ("numeral", "other"):
            counts[kind] = {}
            for side in ("a", "b"):
                hits = []
                for pid, change in chosen.items():
                    record = records[groups[pid][kind]["item_id"]]
                    right, wrong = change[kind]
                    for idx in record["replies_" + side]:
                        tokens = words(rows[idx]["text"])
                        hits.append((right in tokens, wrong in tokens))
                counts[kind][side] = {
                    "n": len(hits),
                    "original": sum(a for a, b in hits),
                    "replacement": sum(b for a, b in hits),
                    "both": sum(a and b for a, b in hits),
                    "original_only_rate": mean(a and not b for a, b in hits),
                }
        report["word_use"][arm] = counts
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(config.load("legacy/v5/configs/counterfactual_567.yaml")), indent=2))
