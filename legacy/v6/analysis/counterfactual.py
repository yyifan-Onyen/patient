"""Audit the supervision and R8 edits in stored rollouts, without loading a model or opening the test split.

bash scripts/run.sh analysis.counterfactual legacy/v5/configs/performance.yaml
"""

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean
from typing import Any

from legacy.v5.patientrsi import iterate
from legacy.v5.patientrsi.baselines.grpo import rewards
from ocd_bench import bench, config, metrics, sampling
from ocd_bench.counterfactual import edit_type
from ocd_bench.spec import FAMILIES, NULL, direction
from ocd_bench.store import read_json, read_jsonl

Row = dict[str, Any]


def summaries(records: list[Row], bank: dict[str, Row], paired: bool, rounds: int, seed: int) -> Row:
    """Within a patient, average repeated draws before averaging patients. For train require both edit types."""
    groups = defaultdict(lambda: defaultdict(list))
    states = {}
    for r in records:
        if r["family"] != "R8":
            continue
        item = bank[r["item_id"].split("@")[0]]
        pid = r["patient_id"]
        state = (item["prefix"], item["disclosed"])
        if item["family"] != "R8" or item["patient_id"] != pid or states.setdefault(pid, state) != state:
            raise ValueError(f"Incompatible R8 state for {pid}")
        groups[pid][edit_type(item)].append(r)
    patients = sorted(pid for pid, g in groups.items() if not paired or len(g) == 2)
    out = {"patients": len(patients), "available": len(groups)}
    gaps = {}
    for kind in ("numeral", "other"):
        by_patient = [groups[p][kind] for p in patients if kind in groups[p]]
        a, b = [[mean(mean(r[key]) for r in rs) for rs in by_patient] for key in ("m_a", "m_b")]
        gaps[kind] = [y - x for x, y in zip(a, b, strict=True)]
        out[kind] = {
            "patients": len(a),
            "accurate": mean(a),
            "wrong": mean(b),
            "wrong_minus_accurate": mean(gaps[kind]),
        }
    if paired:
        diff = [x - y for x, y in zip(gaps["numeral"], gaps["other"], strict=True)]
        out["numeral_minus_other_gap"] = metrics.paired_interval(diff, rounds, seed)
    return out


def replay(
    cfg: Row, cards: dict[str, Row], items: list[Row], replies: list[Row], folder: Path, fidelity: bool
) -> list[Row]:
    plan, judges = sampling.reading_plan(cfg)
    rows = sampling.reading_rows({i["item_id"]: i for i in items}, cards, replies, plan)
    if not fidelity:
        rows = [r for r in rows if not r["key"].startswith("fidelity:")]
    labels = sampling.read(None, judges, rows, cfg["decoding"]["judge"], folder, cfg["inference"]["stage_chunk"])
    return sampling.records(items, cards, replies, sampling.answers_by_reply(rows, labels))


def first_round(cfg: Row, cards: dict[str, Row], items: list[Row], folder: Path) -> list[Row]:
    """The untrained policy's first iterative SFT rollout, before filtering, at training temperature."""
    rows = sampling.patient_rows(items, cards, "standard", cfg["k"], ("a", "b"), cfg["seed"])
    replies = sampling.sample(
        None, cfg["rsi"]["base"], rows, cfg["decoding"]["train"], folder / "replies", cfg["inference"]["stage_chunk"]
    )
    return replay(cfg, cards, items, replies, folder / "readings", False)


def signal(records: list[Row]) -> Row:
    """Variation in raw win rates vs final rewards. Constant scores give no group-relative advantage."""
    varying = sum(len(set(r["u_a"] + r["u_b"])) > 1 for r in records if r["family"] != NULL)
    active = sum(len(set(rewards(r, r["family"] == NULL))) > 1 for r in records)
    return {"groups": len(records), "varying_win_rates": varying, "varying_rewards": active}


def binary_signal(records: list[Row]) -> Row:
    """Verify the centered score identity and exactly marginalize draw subsets without replacement."""
    binary = [r for r in records if r["family"] in ("R4", "R5", "R7", "R8")]
    k = len(binary[0]["m_a"])
    rates = defaultdict(list)
    constant = Counter()
    for r in binary:
        s = direction(r["family"])
        for side, sign in (("a", s), ("b", -s)):
            m = r[f"m_{side}"]
            if len(m) != k or not set(m) <= {0, 1}:
                raise ValueError("Expected equal-sized binary samples")
            for x, u in zip(m, r[f"u_{side}"], strict=True):
                if abs((u - r["ps"]) - sign * (x - mean(m)) / 2) > 1e-10:
                    raise ValueError("Centered win rate differs from the binary identity")
        if len(set(r["u_a"] + r["u_b"])) == 1:
            constant[r["ps"]] += 1
        for n in (1, 2, 4, 8):
            if n > k:
                continue
            # No credit differences iff each side is homogeneous (possibly at different labels).
            homogeneous = 1.0
            for side in ("m_a", "m_b"):
                positives = sum(r[side])
                homogeneous *= (comb(positives, n) + comb(k - positives, n)) / comb(k, n)
            rates[n].append(1 - homogeneous)
    return {
        **signal(binary),
        "constant_by_ps": dict(constant),
        "varying_before_veto_by_draws_per_side": {n: mean(values) for n, values in rates.items()},
    }


def grpo_audit(cfg: Row, cards: dict[str, Row], items: list[Row], folder: Path) -> Row:
    plan = read_json(folder / "grpo_plan.json")
    if plan["items"] != len(items) or plan["num_generations"] != 2 * cfg["k"]:
        raise ValueError("GRPO plan does not match rollout inputs")
    records = []
    for step in range(plan["generations"]):
        gen = folder / "grpo" / f"gen-{step:04d}"
        summary = read_json(gen / "summary.json")
        batch = items[len(records) : len(records) + summary["pairs"]]
        replies = read_json(gen / "rollout.json")
        rows = sampling.patient_rows(batch, cards, "standard", cfg["k"], ("a", "b"), cfg["seed"])
        keys = ("item_id", "side", "k", "seed")
        if any(any(a[k] != b[k] for k in keys) for a, b in zip(replies, rows, strict=True)):
            raise ValueError(f"Unexpected GRPO samples in {gen}")
        rs = replay(cfg, cards, batch, replies, gen / "labels", True)
        reward = [v for r in rs for v in rewards(r, r["family"] == NULL)]
        if len(reward) != summary["replies"] or abs(mean(reward) - summary["mean_reward"]) > 1e-9:
            raise ValueError(f"Reward mismatch in {gen}")
        records.extend(rs)
    if len(records) != len(items):
        raise ValueError("Incomplete GRPO run")
    return {
        "contrast": signal([r for r in records if r["family"] != NULL]),
        "binary": binary_signal(records),
        **{f: signal([r for r in records if r["family"] == f]) for f in (*FAMILIES, NULL)},
    }


def talk_by_style(records: list[Row], cards: dict[str, Row]) -> Row:
    """Check whether the talk score after an order varies with the synthetic conversation style."""
    groups = defaultdict(list)
    for r in records:
        if r["family"] == "R6":
            groups[cards[r["patient_id"]]["style"]].append(r)
    return {
        style: {"patients": len({r["patient_id"] for r in rs}), **metrics.side_means(rs)["R6"]}
        for style, rs in sorted(groups.items())
    }


def audit(cfg: Row) -> Row:
    perf = cfg["performance"]
    root = Path(cfg["paths"]["runs"])
    params = {"rounds": perf["rounds"], "seed": perf["seed"]}
    cards, train = iterate.load_bank(cfg)
    bank = {it["item_id"]: it for it in train}
    folder = root / cfg["grpo"]["match_run"] / "round-1"
    items = [dict(bank[i.split("@")[0]], item_id=i) for i in read_json(folder / "items.json")]
    initial = first_round(cfg, cards, items, folder / "rollout")
    out = {
        "pre_update_train": summaries(initial, bank, paired=True, **params),
        "grpo": grpo_audit(cfg, cards, items, root / perf["process"]["ours_run"]),
        "dev": {},
    }
    dev_cards, dev = bench.load(cfg | {"bench": {"version": "v5"}}, "dev")
    excluded = set(Path(perf["dev_v5_exclude"]).read_text().split())
    kept = {it["item_id"]: it for it in dev if it["item_id"] not in excluded}
    for name in (perf["reference"], perf["ours"]):
        for view in ("v5", "v5_jtest"):
            source = root / perf["arms"][name][view]
            records = [r for r in read_jsonl(source / "records.jsonl") if r["item_id"] not in excluded]
            if len(records) != len(kept) or {r["item_id"] for r in records} != set(kept):
                raise ValueError(f"Incomplete or duplicated records in {source}")
            out["dev"][f"{name}_{view}"] = {
                "sides": metrics.side_means(records),
                "edits": summaries(records, kept, paired=False, **params),
                "R6_by_style": talk_by_style(records, dev_cards),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    args = parser.parse_args()
    print(json.dumps(audit(config.load(args.config)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
