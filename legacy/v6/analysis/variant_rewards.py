"""Reconstruct the training reward from cached inputs and reader answers without inference."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from analysis.counterfactual import replay
from analysis.grpo_variants import VARIANTS, verify_training
from legacy.v5.patientrsi import iterate
from legacy.v5.patientrsi.baselines.grpo import plan, variant_rewards
from legacy.v5.patientrsi.rollout import ratings
from ocd_bench import config, readings, store
from ocd_bench.spec import NULL


def audit(cfg, run):
    cards, bank = iterate.load_bank(cfg)
    lookup = {it["item_id"]: it for it in bank}
    root = Path(cfg["paths"]["runs"]) / run
    schedule = plan(cfg)
    verify_training(root, cfg, schedule)
    counts, distribution = Counter(), Counter()
    variant = cfg["grpo"].get("variant", "full")
    width = cfg["grpo"]["pairs_per_generation"]
    for step in range(schedule["generations"]):
        folder = root / "grpo" / f"gen-{step:04d}"
        summary = store.read_json(folder / "summary.json")
        ids = schedule["items"][step * width : (step + 1) * width]
        batch = [dict(lookup[key.split("@")[0]], item_id=key) for key in ids]
        replies = store.read_json(folder / "rollout.json")
        records = replay(cfg, cards, batch, replies, folder / "labels", variant != "no_veto")
        scores = None
        if variant == "absolute":
            scores = ratings(cfg, None, {it["item_id"]: it for it in batch}, cards, replies, folder / "ratings")
        rewards = []
        for record in records:
            null = record["family"] == NULL
            indices = record["replies_a"] + record["replies_b"]
            if indices != list(range(len(rewards), len(rewards) + len(indices))):
                raise ValueError("Reward does not correspond to draw order")
            values = variant_rewards(record, variant, replies, scores)
            rewards.extend(values)
            group = "control" if null else "direction"
            counts[group] += 1
            counts[group + "_varies"] += len(set(values)) > 1
            if scores is not None and not null:
                valid = [scores[i] for i in indices if readings.valid(replies[i])]
                if not all(x in (1, 2, 3, 4, 5) for x in valid):
                    raise ValueError("Invalid pointwise score")
                distribution.update(int(x) for x in valid)
                counts["ratings_vary"] += len(set(valid)) > 1
        if len(rewards) != summary["replies"] or abs(mean(rewards) - summary["mean_reward"]) > 1e-9:
            raise ValueError(f"Wrong reward for {folder}")
        counts["replies"] += len(rewards)
        counts["invalid"] += sum(not readings.valid(r) for r in replies)
    return {"variant": variant, "counts": counts, "ratings": distribution}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = {}
    for key in ("original", *VARIANTS):
        cfg = config.load(
            "legacy/v5/configs/grpo.yaml" if key == "original" else f"legacy/v5/configs/grpo_{key}_567.yaml"
        )
        run = (
            config.load("legacy/v5/configs/performance.yaml")["performance"]["process"]["ours_run"]
            if key == "original"
            else cfg["run"]
        )
        if args.partial and not (Path(cfg["paths"]["runs"]) / run / "grpo.json").is_file():
            continue
        result[key] = audit(cfg, run)
    print(json.dumps(result, indent=2))
