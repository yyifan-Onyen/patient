"""Settings shared by training and evaluation. PATIENT_CONFIG names the file under configs/ (default: Qwen3-4B)."""

import os
import random
from pathlib import Path

from ocd_bench import bench, config
from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import read_json

CONFIG = config.load(
    Path(__file__).resolve().parents[1] / "configs" / os.environ.get("PATIENT_CONFIG", "reaction4.yaml")
)
TRAINING = CONFIG["training"]
RUNS, CHECKPOINTS = Path(CONFIG["paths"]["runs"]), Path(CONFIG["paths"]["checkpoints"])
RUN = CONFIG["run"]
POLICY = CONFIG["models"][CONFIG["policy"]]
SEEDS = TRAINING["seeds"]
STEPS = TRAINING["steps"]
RESPONSES = TRAINING["responses"]  # per update, for every method
K = CONFIG["k"]
LINES = RESPONSES // K  # clinician lines per GRPO update
PAIRS = LINES // 2
SAMPLING = {m: CONFIG["decoding"][m] | {"max_tokens": TRAINING["max_tokens"]} for m in ("train", "eval")}


def schedule(seed):
    """Cards and the contrasts of one run in training order: the six practices in equal parts, with R0 mixed in."""
    cards, bank = bench.load(CONFIG, "train")
    passed = {i["item_id"]: i["passed"] for i in read_json(CONFIG["rsi"]["admission"])}
    rng = random.Random(seed)
    pools = {f: [i for i in bank if passed[i["item_id"]] and i["family"] == f] for f in (*FAMILIES, NULL)}
    for items in pools.values():
        rng.shuffle(items)
    total = STEPS * PAIRS
    order = list(FAMILIES)
    rng.shuffle(order)
    contrasts = [pools[order[j % len(order)]].pop() for j in range(total)]
    contrasts[total - TRAINING["nulls"] :] = pools[NULL][: TRAINING["nulls"]]
    rng.shuffle(contrasts)
    return cards, contrasts
