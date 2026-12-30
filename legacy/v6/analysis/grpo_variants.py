"""Full-budget development comparisons against the original GRPO run.

No model selection. The same 20 selection cases and 380 contrasts/controls are used
for every arm. Predictions on test cases are never opened. By default all runs must
be complete; --partial explicitly identifies missing runs for monitoring.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from analysis.compare import paired
from analysis.performance import diversity
from legacy.v5.patientrsi.baselines import grpo
from ocd_bench import bench, config, metrics, sampling, store

VARIANTS = ("no_veto", "no_null", "absolute", "seed2", "seed3")


def load_records(folder, items, k):
    data = store.read_jsonl(folder / "records.jsonl")
    for row, it in zip(data, items, strict=True):
        if any(row[key] != it[key] for key in ("item_id", "patient_id", "family")):
            raise ValueError("Different evaluation cohort")
        if len(row["m_a"]) != k or len(row["m_b"]) != k or len(row["faithful"]) != 2 * k:
            raise ValueError("Truncated evaluation")
    return data


def verify_training(root, cfg, schedule):
    """Check the stored arm, group order, training seed of each draw and all 50 batch totals."""
    g = cfg["grpo"]
    seed = g.get("train_seed", cfg["seed"])
    width = g["pairs_per_generation"]
    if store.read_json(root / "grpo_plan.json") != schedule | {"items": len(schedule["items"])}:
        raise ValueError("Logged schedule disagrees with current configuration")
    if "variant" in g:
        ckpt = Path(cfg["paths"]["checkpoints"]) / cfg["run"]
        key = [cfg["_hash"], store.digest(schedule), str(ckpt)]
        if store.read_json(root / "schedule.json") != {"input_hash": store.digest(key), "result": schedule}:
            raise ValueError("Different policy schedule or configuration")
    for i in range(schedule["generations"]):
        folder = root / "grpo" / f"gen-{i:04d}"
        batch = store.read_json(folder / "summary.json")
        if (batch["generation"], batch["pairs"], batch["replies"]) != (i, width, width * 2 * cfg["k"]):
            raise ValueError(f"Invalid budget in {folder}")
        if batch.get("variant", "full") != g.get("variant", "full"):
            raise ValueError("Incorrect training variant")
        ids = schedule["items"][i * width : (i + 1) * width]
        expected = [
            (key, side, j, sampling.row_seed(seed, key, side, j))
            for key in ids
            for side in ("a", "b")
            for j in range(cfg["k"])
        ]
        actual = [(r["item_id"], r["side"], r["k"], r["seed"]) for r in store.read_json(folder / "rollout.json")]
        if actual != expected:
            raise ValueError(f"Wrong item or training seed in {folder}")


def verify_eval(folder, cfg, cards, items, records):
    """Replay cached development draws and labels without any inference."""
    rows = sampling.patient_rows(items, cards, "standard", cfg["k"], ("a", "b", "a2"), cfg["seed"])
    replies = sampling.sample(
        None, "", rows, cfg["decoding"]["eval"], folder / "replies", cfg["inference"]["stage_chunk"]
    )
    if replies != store.read_jsonl(folder / "replies.jsonl"):
        raise ValueError("Development responses differ from cached draws")
    answers = {r["reply"]: r["answers"] for r in store.read_jsonl(folder / "answers.jsonl")}
    if sampling.records(items, cards, replies, answers) != records:
        raise ValueError("Development records disagree with labels")


def summarize(partial=False):
    cfg = config.load("legacy/v5/configs/performance.yaml")
    runs = Path(cfg["paths"]["runs"])
    perf = cfg["performance"]
    cards, items = bench.load(cfg, "dev")
    if cfg["bench"]["version"] != "v3" or len(cards) != 20 or len(items) != 380 or cfg["k"] != 8:
        raise ValueError("Expected v3 selection patients and eight draws per branch")
    base = load_records(runs / perf["arms"][perf["reference"]]["v3"], items, cfg["k"])
    eta = metrics.eta([r["ps_split"] for r in base])
    original = load_records(runs / perf["arms"][perf["ours"]]["v3"], items, cfg["k"])
    output = {"reference_eta": eta, "pairs": len(items), "patients": len(cards), "arms": {}, "pending": []}
    for name in ("original", *VARIANTS):
        current = config.load(
            "legacy/v5/configs/grpo.yaml" if name == "original" else f"legacy/v5/configs/grpo_{name}_567.yaml"
        )
        run = perf["process"]["ours_run"] if name == "original" else current["run"]
        root = runs / run
        if partial and not (root / "grpo.json").exists():
            output["pending"].append(name)
            continue
        result = store.read_json(root / "grpo.json")
        schedule = grpo.plan(current)
        expected = schedule["generations"] * schedule["updates_per_generation"]
        if result["updates"] != expected or result["replies"] != schedule["replies"]:
            raise ValueError(f"Wrong training budget in {run}")
        if (expected, schedule["replies"], current["seed"]) != (250, 32000, 20261207):
            raise ValueError("Changed training budget or evaluation seed")
        verify_training(root, current, schedule)
        folder = root / "dev/grpo"
        records = load_records(folder, items, cfg["k"])
        verify_eval(folder, current, cards, items, records)
        report = metrics.summarize(records, eta)
        if report["DA"] != result["dev"]["DA"] or report["F"] != result["dev"]["F"]:
            raise ValueError("Current dev records disagree with logged result")
        delta = paired(records, original, eta, eta, perf["rounds"], perf["seed"])
        dist, copy = diversity(folder, records, perf["copy_patients"])
        output["arms"][name] = {
            "seed": current["grpo"].get("train_seed", current["seed"]),
            "run": run,
            "records_sha256": store.file_digest(folder / "records.jsonl"),
            "updates": expected,
            "DA": report["DA"],
            "OR": report["OR"],
            "F": report["F"],
            "distinct": dist,
            "copy": copy,
            "PS": report["PS"],
            "paired_vs_full": delta,
        }
    seeds = ["original", "seed2", "seed3"]
    if all(key in output["arms"] for key in seeds):
        values = [output["arms"][key]["DA"] for key in seeds]
        output["seed_DA"] = {"mean": mean(values), "sample_sd": stdev(values)}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    print(json.dumps(summarize(parser.parse_args().partial), indent=2))
