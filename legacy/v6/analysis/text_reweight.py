"""Development-only sensitivity of DA to exact repetitions within the same prompt.

Give each distinct stripped, case-sensitive text the same mass within a branch. If
identical strings receive different readings, average comparisons over their draws.
Keep every contrast and every patient, including branches with a single unique text.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from ocd_bench import bench, config, metrics, store
from ocd_bench.spec import FAMILIES, NULL, direction


def reweighted(row, replies, k):
    weights = []
    distinct = []
    for side in ("a", "b"):
        indices = row[f"replies_{side}"]
        draws = [replies[i] for i in indices]
        if (
            len(draws) != k
            or len(row[f"m_{side}"]) != k
            or any((x["item_id"], x["side"], x["k"]) != (row["item_id"], side, j) for j, x in enumerate(draws))
        ):
            raise ValueError(f"Misaligned draws for {row['item_id']}")
        texts = [x["text"].strip() for x in draws]
        counts = Counter(texts)
        weights.append([1 / (len(counts) * counts[t]) for t in texts])
        distinct.append(len(counts))
    sign = direction(row["family"])
    if metrics.ps(row["m_a"], row["m_b"], sign) != row["ps"]:
        raise ValueError("Wrong raw PS")
    value = sum(
        weights[0][i] * weights[1][j] * metrics.compare(x, y, sign)
        for i, x in enumerate(row["m_a"])
        for j, y in enumerate(row["m_b"])
    )
    return [row["ps"], value, *distinct]


def run(cfg, *, uniform=False):
    perf = cfg["performance"]
    runs = Path(cfg["paths"]["runs"])
    excluded = set(Path(perf["dev_v5_exclude"]).read_text().split())
    if uniform:
        original = store.read_json(runs / "checks-v3-dev-20261207/checks-dev/results.json")
        excluded.update(r["item_id"] for r in original if not r["passed"])
    _, bank = bench.load(cfg | {"bench": {"version": "v5"}}, "dev")
    items = [it for it in bank if it["family"] != NULL and it["item_id"] not in excluded]
    pids = sorted({it["patient_id"] for it in items})
    keys = {(it["patient_id"], it["family"]) for it in items}
    if len(keys) != len(items):
        raise ValueError("Expected one contrast per patient and family")
    rng = random.Random(perf["seed"])
    counts = [Counter(pids)] + [Counter(rng.choices(pids, k=len(pids))) for _ in range(perf["rounds"])]
    w = np.array([[c[it["patient_id"]] for it in items] for c in counts], dtype=float)
    masks = {f: np.array([it["family"] == f for it in items]) for f in FAMILIES}
    for mask in masks.values():
        denom = w[:, mask].sum(axis=1, keepdims=True)
        if (denom == 0).any():
            raise ValueError("Missing family in a bootstrap draw")
        w[:, mask] /= len(masks) * denom
    result = {"patients": len(pids), "contrasts": len(items), "excluded": len(excluded)}
    for view in ("v5", "v5_jtest"):
        scores, report = {}, {}
        for name in (perf["reference"], "dpo", perf["ours"]):
            arm = perf["arms"][name]
            replies = store.read_jsonl(runs / arm["v5"] / "replies.jsonl")
            rows = store.read_jsonl(runs / arm[view] / "records.jsonl")
            by_id = {r["item_id"]: r for r in rows}
            if len(by_id) != len(rows):
                raise ValueError("Repeated item")
            values = []
            for it in items:
                row = by_id[it["item_id"]]
                if any(row[k] != it[k] for k in ("family", "patient_id")):
                    raise ValueError("Benchmark mismatch")
                values.append(reweighted(row, replies, cfg["k"]))
            arr = np.array(values)
            scores[name] = w @ arr[:, :2]
            report[name] = {
                "DA": scores[name][0].tolist(),
                "family_raw_unique_distinct_a_b": {f: arr[mask].mean(axis=0).tolist() for f, mask in masks.items()},
            }
        delta = scores[perf["ours"]] - scores[perf["reference"]]
        for key, vec in (
            ("raw_gain", delta[:, 0]),
            ("unique_gain", delta[:, 1]),
            ("gain_change", delta[:, 1] - delta[:, 0]),
        ):
            report[key] = {"mean": vec[0], "ci95": np.quantile(vec[1:], [0.025, 0.975]).tolist()}
        result[view] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--uniform", action="store_true", help="Also exclude flags from the first 20 v5 cases")
    args = parser.parse_args()
    print(json.dumps(run(config.load(args.config), uniform=args.uniform), indent=2))
