"""Sensitivity check: score same-history DPO replies and the generic willingness pairs on the same R5 cases."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from ocd_bench import config, store

from .stance_probe import STANCES, Scorer, design, grouped, summarize

Row = dict[str, Any]


def select(item: Row, train: Row, second: Row, replies: list[Row]) -> tuple[str, str, str] | None:
    """One faithful example of each class from one identical DPO prompt. Prefer a, then b, first draw."""
    source = item["meta"]["source"]
    for r in (train, second):
        if r["item_id"] != source or r["patient_id"] != item["patient_id"] or r["family"] != "R5":
            raise ValueError("Wrong patient or contrast")
    offset = 0
    for side in ("a", "b"):
        examples = {}
        indices = train["replies_" + side]
        if indices != second["replies_" + side]:
            raise ValueError("Mismatched judge indices")
        readings = zip(indices, train["m_" + side], second["m_" + side], strict=True)
        for i, (index, first, other) in enumerate(readings):
            reply = replies[index]
            if (reply["item_id"], reply["side"], reply["k"]) != (source, side, i):
                raise ValueError("Unaligned reply")
            if first == other and train["faithful"][offset + i] and reply["finish"] == "stop":
                examples.setdefault(first, reply["text"])
        if 0 in examples and 1 in examples:
            if examples[0] == examples[1]:
                raise ValueError("Conflicting labels on identical text")
            return side, examples[1], examples[0]
        offset += len(indices)
    return None


def run(cfg: Row, perf: Row, arm: str) -> Row:
    import torch

    cards, items = design(cfg)
    root = Path(cfg["paths"]["runs"])
    folders = perf["performance"]["arms"]["dpo"]
    replies = store.read_jsonl(root / folders["v5"] / "replies.jsonl")
    judges = [
        {r["item_id"]: r for r in store.read_jsonl(root / folders[view] / "records.jsonl")}
        for view in ("v5", "v5_jtest")
    ]
    scorer = Scorer(cfg["arms"][arm])
    scores = {"willingness": {}, "disclosure": {}, "disclosure_minus_willingness": {}}
    selected = {}
    start = time.monotonic()
    with torch.inference_mode():
        for item, lines in grouped(items):
            if item["base_family"] != "R5":
                continue
            source, pid = item["meta"]["source"], item["patient_id"]
            pair = select(item, judges[0][source], judges[1][source], replies)
            if pair is None:
                continue
            selected[pid] = pair
            ratios = scorer.score(cards[pid], item, lines, (*STANCES["R5"], pair[1:]))
            for name, row in ratios.items():
                generic, disclosure = row[:2], row[2]
                scores["willingness"].setdefault(pid, {})[name] = generic
                scores["disclosure"].setdefault(pid, {})[name] = [disclosure]
                scores["disclosure_minus_willingness"].setdefault(pid, {})[name] = [disclosure - sum(generic) / 2]
            if len(selected) % 5 == 0:
                print(f"{arm} {len(selected)} histories in {time.monotonic() - start:.1f}s", file=sys.stderr)
    return {
        "arm": arm,
        "pair_hash": store.digest(selected),
        "from_normalization": sum(p[0] == "a" for p in selected.values()),
        **{k: summarize(v, "R5", cfg["bootstrap"], cfg["seed"]) for k, v in scores.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("performance")
    parser.add_argument("arm", choices=("qwen3_4b", "grpo"))
    args = parser.parse_args()
    print(json.dumps(run(config.load(args.config), config.load(args.performance), args.arm), indent=2, allow_nan=False))
