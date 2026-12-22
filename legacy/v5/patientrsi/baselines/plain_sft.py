"""Plain SFT baseline (GOAL §4.3): one LoRA SFT on the patient turns of the synthetic training sessions.

Every patient turn of a training patient's opening and of each family tail becomes one row whose input is the same
format as at test time (standard prompt, card, the conversation before the turn, the therapist line just before it).
This tests whether imitating well-formed sessions already makes the patient responsive.
"""

from pathlib import Path
from typing import Any

from ocd_bench import bench
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import patient_messages
from ocd_bench.store import write_json
from legacy.v5.patientrsi import iterate, sft


def session_rows(cards: dict[str, dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows, seen = [], set()
    for item in items:
        card = cards[item["patient_id"]]
        prefix = item["prefix"]
        for t, turn in enumerate(prefix):
            if turn["speaker"] != "patient" or t == 0:
                continue
            key = (item["patient_id"], tuple(x["text"] for x in prefix[: t + 1]))
            if key in seen:
                continue
            seen.add(key)
            messages = patient_messages(card, prefix[: t - 1], prefix[t - 1]["text"], "standard")
            rows.append({"messages": [*messages, {"role": "assistant", "content": turn["text"]}]})
    return rows


def run(config: dict[str, Any]) -> dict[str, Any]:
    run_dir, ckpt = iterate.dirs(config)
    cards, items = bench.load(config, "train")
    rows = session_rows(cards, items)
    trained = sft.train(config, ckpt / "sft", config["rsi"]["base"], rows, run_dir / "logs")
    workers = Workers(config, run_dir)
    try:
        dev = iterate.dev_check(config, workers, trained, Path(run_dir) / "dev" / "sft")
    finally:
        workers.stop_all()
    summary = {"model": trained, "rows": len(rows), "dev": dev}
    write_json(run_dir / "sft.json", summary)
    return summary
