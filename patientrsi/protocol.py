"""Shared v6 protocol and deterministic pair schedules."""

import random
from pathlib import Path

from ocd_bench import bench, config
from ocd_bench.inference.client import Workers
from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import read_json

CONFIG = config.load(Path(__file__).resolve().parents[1] / "configs/acl.yaml")
EXP = CONFIG["experiment"]
ROOT = Path(CONFIG["paths"]["runs"]) / CONFIG["run"]
CKPT = Path(CONFIG["paths"]["checkpoints"]) / CONFIG["run"]
BASE = CONFIG["models"]["qwen3_4b"]
JUDGES = {"judge": CONFIG["judge"], "judge_hi": CONFIG["judge_hi"]}
K = CONFIG["k"]
STEPS = EXP["steps"]
BATCH = EXP["responses"]
PAIRS = BATCH // (2 * K)
SEEDS = EXP["seeds"]
TRAIN = dict(CONFIG["decoding"]["train"], max_tokens=EXP["max_tokens"])
EVAL = dict(CONFIG["decoding"]["eval"], max_tokens=EXP["max_tokens"])


def pool():
    return Workers(CONFIG, ROOT)


def schedule(seed, replace=False):
    cards, bank = bench.load(CONFIG, "train")
    passed = {i["item_id"]: i["passed"] for i in read_json(Path(CONFIG["rsi"]["admission"]))}
    rng = random.Random(seed)
    families = {f: [i for i in bank if passed[i["item_id"]] and i["family"] == f] for f in (*FAMILIES, NULL)}
    for items in families.values():
        rng.shuffle(items)
    n = STEPS * PAIRS
    order = list(FAMILIES)
    rng.shuffle(order)
    direction = [families[order[j % 6]].pop() for j in range(n)]
    cut = n - EXP["nulls"]
    ids = list(range(n))
    rng.shuffle(ids)
    return cards, [direction[j] if j < cut or replace else families[NULL][j - cut] for j in ids]
