"""Compare alternative rewards on identical stored GRPO samples. No optimization."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from analysis.counterfactual import replay
from legacy.v5.patientrsi import iterate
from legacy.v5.patientrsi.baselines.grpo import plan, variant_rewards
from legacy.v5.patientrsi.rollout import ratings
from ocd_bench import config, readings, sampling, store
from ocd_bench.inference.client import Workers
from ocd_bench.spec import NULL


def audit(cfg, workers, folder):
    root = Path(cfg["paths"]["runs"]) / cfg["performance"]["process"]["ours_run"]
    cards, bank = iterate.load_bank(cfg)
    lookup = {it["item_id"]: it for it in bank}
    schedule = plan(cfg)
    distribution, counts = Counter(), Counter()
    width = cfg["grpo"]["pairs_per_generation"]
    for step in range(schedule["generations"]):
        src = root / "grpo" / f"gen-{step:04d}"
        summary = store.read_json(src / "summary.json")
        ids = schedule["items"][step * width : (step + 1) * width]
        batch = [dict(lookup[key.split("@")[0]], item_id=key) for key in ids]
        rows = sampling.patient_rows(batch, cards, "standard", cfg["k"], ("a", "b"), cfg["seed"])
        replies = store.read_json(src / "rollout.json")
        if any(any(a[k] != b[k] for k in ("item_id", "side", "k", "seed")) for a, b in zip(replies, rows, strict=True)):
            raise ValueError(f"Wrong sample in {src}")
        records = replay(cfg, cards, batch, replies, src / "labels", True)
        full = [v for rec in records for v in variant_rewards(rec, "full", replies)]
        if len(full) != summary["replies"] or abs(mean(full) - summary["mean_reward"]) > 1e-9:
            raise ValueError(f"Reward mismatch in {src}")
        scores = ratings(cfg, workers, {it["item_id"]: it for it in batch}, cards, replies, folder / f"gen-{step:04d}")
        for rec in records:
            if rec["family"] == NULL:
                continue
            counts["groups"] += 1
            indices = rec["replies_a"] + rec["replies_b"]
            raw = [scores[i] for i in indices if readings.valid(replies[i])]
            distribution.update(raw)
            counts["ratings_vary_valid"] += len(set(raw)) > 1
            has_signal = {}
            for variant in ("full", "no_veto", "absolute"):
                values = variant_rewards(rec, variant, replies, scores)
                varies = len(set(values)) > 1
                counts[variant] += varies
                has_signal[variant] = varies
            counts["both_full_and_absolute"] += has_signal["full"] and has_signal["absolute"]
    return {"valid_scores": dict(distribution), "varying": dict(counts)}


if __name__ == "__main__":
    cfg = config.load(sys.argv[1])
    folder = Path(cfg["paths"]["runs"]) / cfg["run"]
    workers = Workers(cfg, folder)
    try:
        output = audit(cfg, workers, folder)
        store.write_json(folder / "summary.json", output)
        print(json.dumps(output, indent=2))
    finally:
        workers.stop_all()
