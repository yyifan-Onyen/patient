"""Iterative SFT (GOAL §3.4) and its one-shot ablation (§4.4).

Round r: draw bank items by q_r (§3.1), roll out with theta_{r-1}, select the high-scoring replies (§3.2-3.3), LoRA SFT
from theta_{r-1} for one epoch, then check on the development split with J_train. Stop and keep theta_{r-1} if DA
falls, or OR or F gets worse by more than ``tolerance``; at most R rounds. The scoring and null-share ablations are
this loop with other config values; one-shot draws all rounds' data from theta_0 and trains once.
"""

import time
from itertools import pairwise
from pathlib import Path
from typing import Any

from ocd_bench import bench, evaluate, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.store import cached, digest, read_json, read_jsonl, write_json, write_jsonl
from legacy.v5.patientrsi import probing, rollout, sft


def dirs(config: dict[str, Any]) -> tuple[Path, Path]:
    return Path(config["paths"]["runs"]) / config["run"], Path(config["paths"]["checkpoints"]) / config["run"]


def dev_check(config: dict[str, Any], workers: Workers, model: str, folder: Path) -> dict[str, Any]:
    cards, items = bench.load(config, "dev")
    replies, records, answers = evaluate.collect(
        config, workers, model, "standard", items, cards, folder, config["decoding"]["eval"]
    )
    write_jsonl(folder / "replies.jsonl", replies)
    write_jsonl(folder / "records.jsonl", records)
    evaluate.write_answers(folder, answers)
    inputs = {"model": model, "items": [it["item_id"] for it in items], "judge": config["judge"], "k": config["k"]}
    inputs["readings"] = sampling.reading_plan(config)
    inputs["records"] = digest(records)

    def compute() -> dict[str, Any]:
        summary = evaluate.summarize(records, int(config["bootstrap"]), int(config["seed"]))
        summary["fail"] = probing.fail_rates(records)
        return summary

    return cached(folder / "summary.json", inputs, compute)


def admitted(items: list[dict[str, Any]], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bank admission (GOAL §3.1): the items whose judge check passed; ``results`` must cover the whole split."""
    passed = {r["item_id"]: bool(r["passed"]) for r in results}
    missing = [it["item_id"] for it in items if it["item_id"] not in passed]
    if missing:
        raise ValueError(f"the admission check does not cover {len(missing)} bank items, e.g. {missing[:3]}")
    return [it for it in items if passed[it["item_id"]]]


def load_bank(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Training cards and admitted bank items; ``rsi.admission``: results.json of a judge check of the train split."""
    cards, items = bench.load(config, "train")
    path = config["rsi"].get("admission")
    if path:
        items = admitted(items, read_json(Path(path)))
    return cards, items


def stop_reason(previous: dict[str, Any], current: dict[str, Any], tolerance: float) -> str | None:
    if current["DA"] < previous["DA"]:
        return f"DA fell from {previous['DA']:.4f} to {current['DA']:.4f}"
    for key in ("OR", "F"):
        if current[key] - previous[key] > tolerance:
            return f"{key} rose from {previous[key]:.4f} to {current[key]:.4f}"
    return None


def round_weights(config: dict[str, Any], dev_folder: Path) -> dict[str, float]:
    """q_r from the previous model's development records, with the configured failure rule (``rsi.fail_ties``)."""
    rsi = config["rsi"]
    fail = probing.fail_rates(read_jsonl(dev_folder / "records.jsonl"), ties=bool(rsi.get("fail_ties", False)))
    return probing.family_weights(fail, float(rsi["eps"]))


def record_time(path: Path, clock: list[float], pairs: int, rows: int) -> None:
    """GOAL §4.5(d): wall-clock seconds of rollout (sampling, readings, fidelity), SFT and the development check, on
    both GPUs. Written once: a job that resumes a round from its stored stages would time the cached parts as ~0."""
    if path.exists():
        return
    stages = dict(zip(("rollout", "sft", "dev"), (b - a for a, b in pairwise(clock)), strict=True))
    write_json(path, {"seconds": stages, "pairs": pairs, "rows": rows, "started": clock[0], "gpus": 2})


def instances(bank: dict[str, dict[str, Any]], ids: list[str], tag: str) -> list[dict[str, Any]]:
    """Copies of the drawn items with unique ids (an item drawn twice gets new sampling seeds)."""
    seen: dict[str, int] = {}
    out = []
    for i in ids:
        seen[i] = seen.get(i, 0) + 1
        out.append(dict(bank[i], item_id=f"{i}@{tag}.{seen[i]}"))
    return out


def run(config: dict[str, Any]) -> dict[str, Any]:
    rsi = config["rsi"]
    run_dir, ckpt = dirs(config)
    cards, bank_items = load_bank(config)
    bank = {it["item_id"]: it for it in bank_items}
    workers = Workers(config, run_dir)
    model = rsi["base"]
    history: list[dict[str, Any]] = []
    try:
        dev = dev_check(config, workers, model, run_dir / "dev" / "round-0")
        history.append({"round": 0, "model": model, "dev": dev})
        for r in range(1, int(rsi["rounds"]) + 1):
            weights = round_weights(config, run_dir / "dev" / f"round-{r - 1}")
            ids = probing.draw(
                bank_items, weights, int(rsi["pairs"]), float(rsi["null_share"]), int(config["seed"]) + r
            )
            items = instances(bank, ids, f"r{r}")
            write_json(run_dir / f"round-{r}" / "items.json", [it["item_id"] for it in items])
            clock = [time.time()]
            rows = rollout.collect(config, workers, model, items, cards, run_dir / f"round-{r}" / "rollout", r)
            workers.stop_all()  # free GPU memory for SFT
            clock.append(time.time())
            trained = sft.train(config, ckpt / f"round-{r}", model, rows, run_dir / "logs")
            clock.append(time.time())
            dev = dev_check(config, workers, trained, run_dir / "dev" / f"round-{r}")
            clock.append(time.time())
            record_time(run_dir / f"round-{r}" / "timing.json", clock, len(items), len(rows))
            reason = stop_reason(history[-1]["dev"], dev, float(rsi["tolerance"]))
            receipt = read_json(ckpt / f"round-{r}" / "training.json")
            history.append(
                {
                    "round": r,
                    "model": trained,
                    "q": weights,
                    "rows": len(rows),
                    "updates": receipt["updates"],
                    "dev": dev,
                    "stopped": reason,
                }
            )
            write_json(run_dir / "rounds.json", rounds_summary(history))
            if reason:
                break
            model = trained
    finally:
        workers.stop_all()
    summary = rounds_summary(history)
    write_json(run_dir / "rounds.json", summary)
    return summary


def rounds_summary(history: list[dict[str, Any]]) -> dict[str, Any]:
    kept = [h for h in history if not h.get("stopped")]
    last = kept[-1]
    return {
        "kept_round": last["round"],
        "model": last["model"],
        "total_updates": sum(h.get("updates", 0) for h in kept),
        "rounds": [
            {k: h.get(k) for k in ("round", "model", "q", "rows", "updates", "stopped")}
            | {"DA": h["dev"]["DA"], "OR": h["dev"]["OR"], "F": h["dev"]["F"], "PS": h["dev"]["PS"]}
            for h in history
        ],
    }


def oneshot_budget(main: dict[str, Any], rounds: int | None) -> tuple[int, int]:
    """Rounds and SFT updates One-shot matches: the main run's kept rounds (GOAL §4.4), or the first ``rounds``."""
    n = int(rounds or main["kept_round"])
    trained = [h for h in main["rounds"] if 1 <= h["round"] <= n and h.get("updates")]
    if len(trained) != n:
        raise ValueError(f"the main run has no {n} trained rounds to match")
    return n, sum(int(h["updates"]) for h in trained)


def oneshot(config: dict[str, Any]) -> dict[str, Any]:
    """All of PatientRSI's kept rounds' pairs drawn at q_1 and rolled out by theta_0; one SFT with as many updates.
    ``rsi.oneshot_rounds`` (exploratory, not the GOAL ablation) matches that many of the main run's rounds instead."""
    rsi = config["rsi"]
    run_dir, ckpt = dirs(config)
    main = read_json(Path(config["paths"]["runs"]) / rsi["match_run"] / "rounds.json")
    rounds, updates = oneshot_budget(main, rsi.get("oneshot_rounds"))
    cards, bank_items = load_bank(config)
    bank = {it["item_id"]: it for it in bank_items}
    weights = next(h["q"] for h in main["rounds"] if h["round"] == 1)  # the main run's q_1, whatever its failure rule
    items = []
    for r in range(1, rounds + 1):
        ids = probing.draw(bank_items, weights, int(rsi["pairs"]), float(rsi["null_share"]), int(config["seed"]) + r)
        items += instances(bank, ids, f"r{r}")
    workers = Workers(config, run_dir)
    try:
        clock = [time.time()]
        rows = rollout.collect(config, workers, rsi["base"], items, cards, run_dir / "oneshot" / "rollout")
        workers.stop_all()
        clock.append(time.time())
        matched = dict(config, sft=dict(config["sft"], max_steps=updates))
        trained = sft.train(matched, ckpt / "oneshot", rsi["base"], rows, run_dir / "logs")
        clock.append(time.time())
        dev = dev_check(config, workers, trained, run_dir / "dev" / "oneshot")
        clock.append(time.time())
        record_time(run_dir / "oneshot" / "timing.json", clock, len(items), len(rows))
    finally:
        workers.stop_all()
    summary = {"model": trained, "rows": len(rows), "rounds": rounds, "updates": updates, "dev": dev}
    write_json(run_dir / "oneshot.json", summary)
    return summary


def retrain(config: dict[str, Any]) -> dict[str, Any]:
    """Sensitivity of one round's SFT step on the development split (GOAL §二: tuning only on dev): the parent of
    ``retrain.round`` of ``retrain.from_run`` is trained again on that round's selected rows with this config's
    ``sft``, then checked like a round."""
    rt = config["retrain"]
    source = Path(config["paths"]["checkpoints"]) / rt["from_run"] / f"round-{int(rt['round'])}"
    receipt = read_json(source / "training.json")
    rows = read_json(Path(receipt["model"]).parent / "data" / "train.json")
    parent = receipt["plan"]["parent"]
    if digest(rows) != receipt["plan"]["rows"]:
        raise RuntimeError(f"{source}: stored rows do not match the round's training receipt")
    run_dir, ckpt = dirs(config)
    workers = Workers(config, run_dir)
    try:
        trained = sft.train(config, ckpt / "retrain", parent, rows, run_dir / "logs")
        dev = dev_check(config, workers, trained, run_dir / "dev" / "retrain")
    finally:
        workers.stop_all()
    updates = read_json(ckpt / "retrain" / "training.json")["updates"]
    summary = {"from": str(source), "parent": parent, "sft": config["sft"], "rows": len(rows), "updates": updates}
    summary |= {"model": trained, "dev": {k: dev[k] for k in ("DA", "OR", "F", "UC", "PS")}}
    write_json(run_dir / "retrain.json", summary)
    return summary
