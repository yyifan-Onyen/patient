"""GOAL §4.5(c): how the replies behave, per evaluation folder (records.jsonl + replies.jsonl).

The four typical failures of GOAL §4.2 (3) (``evaluate.failure_rates``), the mean reply length in words, and distinct-n
(distinct n-grams over all n-grams of the a and b replies, lower-cased, whitespace tokens; n = 1, 2, 3), to check
whether recursive training narrows the output.

Usage: ``python -m analysis.behavior <evaluation folder> [...]`` prints one JSON object per folder.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench.evaluate import failure_rates
from ocd_bench.store import read_jsonl


def distinct(texts: list[str], n: int) -> float:
    grams = []
    for text in texts:
        words = text.lower().split()
        grams += [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams) if grams else float("nan")


def describe(records: list[dict[str, Any]], replies: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [r["text"] for r in replies if r["side"] in ("a", "b") and r["text"].strip()]
    return {
        "failures": failure_rates(records),
        "replies": len(texts),
        "words": mean(len(t.split()) for t in texts),
        "distinct": {str(n): distinct(texts, n) for n in (1, 2, 3)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        out = describe(read_jsonl(folder / "records.jsonl"), read_jsonl(folder / "replies.jsonl"))
        print(json.dumps({"folder": str(folder), **out}))


if __name__ == "__main__":
    main()
