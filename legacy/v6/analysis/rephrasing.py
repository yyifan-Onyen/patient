"""Recombine development paraphrases into both branches of each contrast, using stored readings only."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ocd_bench import bench, config, metrics, store
from ocd_bench.spec import BAD, FAMILIES, GOOD, NULL, direction

Row = dict[str, Any]


def match(items: list[Row]) -> list[tuple[Row, Row, Row]]:
    """Keep a contrast only when its two original/paraphrase controls are both admitted."""
    bank = {}
    for item in items:
        if item["family"] == NULL and not item["meta"].get("slot"):
            continue
        key = (item["patient_id"], item["base_family"], item["pole"])
        if key in bank:
            raise ValueError(f"Duplicate item for {key}")
        bank[key] = item
    groups = []
    for (pid, family, pole), original in bank.items():
        if pole is not None:
            continue
        a, b = (bank.get((pid, family, p)) for p in (GOOD, BAD))
        if a is None or b is None:
            continue
        if any(original[k] != a[k] or original[k] != b[k] for k in ("prefix", "disclosed")):
            raise ValueError(f"Different histories for {pid}, {family}")
        if (original["line_a"], original["line_b"]) != (a["line_a"], b["line_a"]):
            raise ValueError(f"Different anchors for {pid}, {family}")
        groups.append((original, a, b))
    return groups


def scores(groups: list[tuple[Row, Row, Row]], records: list[Row], k: int) -> np.ndarray:
    """Same patients, three measurements: original, new draws at original, both reworded."""
    lookup = {row["item_id"]: row for row in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate records")
    result = []
    for group in groups:
        orig, left, right = (lookup[item["item_id"]] for item in group)
        for item, row in zip(group, (orig, left, right), strict=True):
            if any(item[key] != row[key] for key in ("patient_id", "family", "base_family")):
                raise ValueError("Record/benchmark mismatch")
            if len(row["m_a"]) != k or len(row["m_b"]) != k:
                raise ValueError("Missing readings")
        sign = direction(orig["family"])
        if orig["ps"] != metrics.ps(orig["m_a"], orig["m_b"], sign):
            raise ValueError("Incorrect original score")
        result.append([orig["ps"], *(metrics.ps(left[field], right[field], sign) for field in ("m_a", "m_b"))])
    return np.array(result)


def audit(cfg: Row, *, nonselection: bool = False, omit_r4: bool = False, no_null: bool = False) -> Row:
    perf = cfg["performance"]
    if no_null:
        variant = {
            "v5": config.load("legacy/v5/configs/dev_v5_variants_567.yaml")["run"] + "/no_null",
            "v5_jtest": config.load("legacy/v5/configs/reread_v5_variants_567.yaml")["run"] + "/no_null",
        }
        perf = perf | {"reference": perf["ours"], "ours": "no_null", "arms": perf["arms"] | {"no_null": variant}}
    _, dev = bench.load(cfg | {"bench": {"version": "v5"}}, "dev")
    excluded = set(Path(perf["dev_v5_exclude"]).read_text().split())
    groups = match([r for r in dev if r["item_id"] not in excluded])
    if nonselection:
        groups = [g for g in groups if "dev-021" <= g[0]["patient_id"] <= "dev-060"]
    if omit_r4:
        groups = [g for g in groups if g[0]["family"] != "R4"]
    pids = [i["patient_id"] for i, _, _ in groups]
    families = [i["family"] for i, _, _ in groups]
    patients = sorted(set(pids))
    rng = random.Random(perf["seed"])
    counts = [Counter(patients)] + [Counter(rng.choices(patients, k=len(patients))) for _ in range(perf["rounds"])]
    weights = np.array([[c[pid] for pid in pids] for c in counts], dtype=float)
    masks = {f: np.array(families) == f for f in FAMILIES if not (omit_r4 and f == "R4")}
    for mask in masks.values():
        denom = weights[:, mask].sum(axis=1, keepdims=True)
        if (denom == 0).any():
            raise ValueError("At least one patient resample is missing a family")
        weights[:, mask] /= denom * len(masks)
    result = {"patients": len(patients), "groups": len(groups), "counts": Counter(families)}
    names = ("original", "redraw", "rephrased")
    for view in ("v5", "v5_jtest"):
        arms = {}
        report = {}
        for arm in (perf["reference"], perf["ours"]):
            root = Path(cfg["paths"]["runs"]) / perf["arms"][arm][view]
            data = scores(groups, store.read_jsonl(root / "records.jsonl"), cfg["k"])
            arms[arm] = weights @ data
            report[arm] = {
                "DA": dict(zip(names, arms[arm][0], strict=True)),
                "family_PS": {f: dict(zip(names, data[mask].mean(axis=0), strict=True)) for f, mask in masks.items()},
            }
        delta = arms[perf["ours"]] - arms[perf["reference"]]
        contrasts = dict(zip(names, delta.T, strict=True))
        contrasts["rephrased_minus_original"] = delta[:, 2] - delta[:, 0]
        contrasts["rephrased_minus_redraw"] = delta[:, 2] - delta[:, 1]
        report["paired_gain"] = {
            key: {"mean": values[0], "ci95": np.quantile(values[1:], (0.025, 0.975)).tolist()}
            for key, values in contrasts.items()
        }
        result[view] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--nonselection", action="store_true", help="Keep only the 40 patients outside model selection")
    parser.add_argument("--no-null", action="store_true", help="Compare extra contrasts against the full GRPO run")
    parser.add_argument(
        "--omit-r4", action="store_true", help="Exclude the topic-changing contrast, average five families"
    )
    args = parser.parse_args()
    result = audit(config.load(args.config), nonselection=args.nonselection, omit_r4=args.omit_r4, no_null=args.no_null)
    print(json.dumps(result, indent=2, allow_nan=False))
