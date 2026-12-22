"""Reconstruct the v6 item-level 14B audit without sampling any test patient.

Replay the exact question hashes in stored chunks. For dev/test, re-use labels from the
previous bank only on unchanged items. A rechecked bundle supersedes all its old labels.
The historical v5 main table uses its own exclusion list, not this uniform audit.
"""

import json
from collections import Counter
from pathlib import Path

from ocd_bench import bench, checks, config, store


def indexed(rows):
    result = {row["item_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate item ID")
    return result


def consolidate(before, after, original, review):
    if before.keys() != after.keys() or original.keys() != before.keys() or not review.keys() <= after.keys():
        raise ValueError("Incompatible coverage")
    changed = {key for key in after if after[key] != before[key]}
    if changed - review.keys():
        raise ValueError("Changed item without review")
    labels = original | review
    for key, row in labels.items():
        if any(row[field] != after[key][field] for field in ("item_id", "family", "base_family")):
            raise ValueError(f"Mismatched label for {key}")
        if row["passed"] != (not row["rules"] and not row["judge_failed"]):
            raise ValueError(f"Inconsistent decision for {key}")
    failed = {k for k, row in labels.items() if not row["passed"]}
    return {
        "pairs": len(after),
        "passed": len(after) - len(failed),
        "failed_by_family": dict(Counter(after[k]["family"] for k in sorted(failed))),
        "prefix_flags_separate": sum(bool(r["prefix_flags"]) for r in labels.values()),
        "changed": len(changed),
        "reviewed": len(review),
        "review_failed": len(review.keys() & failed),
        "changed_failed": len(changed & failed),
        "excluded": sorted(failed),
    }


def replay(cfg, folder, split, cards, bank):
    stored = store.read_json(folder / "results.json")
    items = [bank[row["item_id"]] for row in stored]
    # None forbids generation. A missing or stale chunk fails this audit.
    labels = checks.check_pairs(
        None,
        cfg["judge"],
        items,
        cards,
        cfg["decoding"]["judge"],
        folder / "labels",
        cfg["inference"]["stage_chunk"],
        cfg["checks"]["reason"],
    )
    if stored != labels:
        raise ValueError(f"Replay differs for {split} at {folder}")
    return indexed(stored)


def audit(cfg, split):
    runs = Path(cfg["paths"]["runs"])
    old_version = "v4" if split == "test" else "v3"

    def load(version):
        cards, items = bench.load(cfg | {"bench": {"version": version}}, split)
        return cards, indexed(items)

    old_cards, old = load(old_version)
    cards, before = load("v5")
    final_cards, after = load("v6")
    if cards != final_cards or not old_cards.items() <= cards.items() or not old.items() <= before.items():
        raise ValueError(f"Earlier source not contained in {split}")

    def checked(run, bank):
        return replay(cfg, runs / run / f"checks-{split}", split, cards, bank)

    first = checked(f"checks-{old_version}-{split}-20261207", old)
    new = checked(f"checks-v5-{split}-new-20261207", before)
    if first.keys() != old.keys() or first.keys() & new.keys():
        raise ValueError("Historical checks overlap or have missing IDs")
    review = {}
    if split != "train":
        folder = "checks-v6-fix-20261207"
        bundles = store.read_json(runs / folder / "subsets" / f"changed-{split}.json")
        subset, items = bench.assemble_all(bundles, split)
        if not subset.items() <= cards.items() or not indexed(items).items() <= after.items():
            raise ValueError("Review input differs from v6")
        review = checked(folder, after)
        if review.keys() != indexed(items).keys():
            raise ValueError("Incomplete recheck")
    elif indexed(store.read_json(cfg["rsi"]["admission"])) != (first | new):
        raise ValueError("Training admission differs from the two source runs")
    stats = consolidate(before, after, first | new, review)
    stats["historical_failed"] = sum(not r["passed"] for r in first.values())
    stats["new_failed"] = sum(not r["passed"] for r in new.values())
    stats["manifest"] = store.read_json(Path(cfg["paths"]["data"]) / "bench-v6" / f"manifest-{split}.json")
    if split == "dev":
        excluded = set((runs / "exclusions/dev_v5_14b_failed_20261207.txt").read_text().split())
        if excluded != {k for k, r in new.items() if not r["passed"]}:
            raise ValueError("v5 exclusion list differs from review")
    return stats


if __name__ == "__main__":
    cfg = config.load("legacy/v5/configs/checks_v6.yaml")
    cfg["rsi"]["admission"] = config.load("legacy/v5/configs/bench_v6.yaml")["rsi"]["admission"]
    results = {split: audit(cfg, split) for split in bench.SPLITS}
    print(json.dumps(results, indent=2, sort_keys=True))
