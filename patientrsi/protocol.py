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
SEED = TRAINING["seed"]
K = CONFIG["k"]
STEPS = TRAINING["steps"]
LINES = TRAINING["lines"]  # clinician lines per step
BATCH = TRAINING["batch"] * K  # replies per update, for every method
UPDATES = STEPS * LINES * K // BATCH
SAMPLING = {m: CONFIG["decoding"][m] | {"max_tokens": TRAINING["max_tokens"]} for m in ("train", "eval")}


def epochs(data, size, rng):
    """``size`` examples in a new random order on every pass over the data."""
    out = []
    while len(out) < size:
        out += rng.sample(data, len(data))
    return out[:size]


def schedule(seed, steps=STEPS):
    """Cards and the contrasts of one run in training order: the six practices in equal parts, with R0 mixed in. A
    longer run begins with the contrasts of the shorter one."""
    cards, bank = bench.load(CONFIG, "train")
    passed = {i["item_id"]: i["passed"] for i in read_json(CONFIG["rsi"]["admission"])}
    rng, total = random.Random(seed), TRAINING["block"] * LINES // 2
    nulls = round(total * TRAINING["nulls"])
    sizes = {f: (total - nulls + i) // len(FAMILIES) for i, f in enumerate(rng.sample(FAMILIES, len(FAMILIES)))}
    contrasts = []
    for _ in range(0, steps, TRAINING["block"]):
        block = []
        for family, size in (*sizes.items(), (NULL, nulls)):
            block += epochs([i for i in bank if passed[i["item_id"]] and i["family"] == family], size, rng)
        rng.shuffle(block)
        contrasts += block
    return cards, contrasts[: steps * LINES // 2]
