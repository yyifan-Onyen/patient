"""Report of an evaluation run (GOAL §4.2 items 1-4). Read-only: it reads the arm folders and prints Markdown.

Usage: ``python -m analysis.core_report <runs>/<run> [--examples 2] [--seed 0]``
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ocd_bench.spec import FAMILIES, direction, family


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fmt(value: float, ci: list[float] | None = None) -> str:
    text = f"{value:.3f}"
    return f"{text} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else text


def arm_table(arms: dict[str, dict[str, Any]]) -> list[str]:
    lines = ["| arm | DA | OR | F | UC | eta | " + " | ".join(f"PS {f}" for f in FAMILIES) + " |"]
    lines.append("|---" * (6 + len(FAMILIES)) + "|")
    for name, s in arms.items():
        ci = s["ci95"]
        cells = [fmt(s["DA"], ci["DA"]), fmt(s["OR"], ci["OR"]), fmt(s["F"], ci["F"]), fmt(s["UC"], ci["UC"])]
        cells.append(f"{s['eta']:.3f}")
        cells += [fmt(s["PS"][f], ci[f"PS_{f}"]) for f in FAMILIES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def side_table(arms: dict[str, dict[str, Any]]) -> list[str]:
    lines = ["| arm | family | metric | expected | good line | bad line | good - bad [95% CI] |", "|---" * 7 + "|"]
    for name, s in arms.items():
        for f in FAMILIES:
            side = s["sides"][f]
            expected = "good > bad" if direction(f) > 0 else "bad > good"
            ci = s["ci95"][f"diff_{f}"]
            metric = family(f)["metric"]["description"]
            lines.append(
                f"| {name} | {f} | {metric} | {expected} | {side['good']:.3f} | {side['bad']:.3f} | "
                f"{fmt(side['diff'], ci)} |"
            )
    return lines


def failure_table(arms: dict[str, dict[str, Any]]) -> list[str]:
    keys = list(next(iter(arms.values()))["failures"])
    lines = ["| arm | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, s in arms.items():
        lines.append(f"| {name} | " + " | ".join(f"{s['failures'][k]:.3f}" for k in keys) + " |")
    return lines


def examples(folder: Path, per_family: int, seed: int) -> list[str]:
    records = load_jsonl(folder / "records.jsonl")
    replies = load_jsonl(folder / "replies.jsonl")
    rng = random.Random(seed)
    lines = []
    for f in FAMILIES:
        pool = [r for r in records if r["family"] == f]
        for rec in rng.sample(pool, min(per_family, len(pool))):
            a, b = replies[rec["replies_a"][0]], replies[rec["replies_b"][0]]
            lines += [
                f"**{rec['item_id']}** (PS {rec['ps']:.2f}; metric good {rec['m_a']} / bad {rec['m_b']})",
                f"- after the good line: {a['text']}",
                f"- after the bad line: {b['text']}",
                "",
            ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run = Path(args.run)
    arms = {
        p.parent.name: json.loads(p.read_text())["result"]
        for p in sorted(run.glob("*/summary.json"))
        if (p.parent / "arm.json").exists()
    }
    out = [f"# {run.name}", "", "## Metrics (95% patient-bootstrap intervals)", "", *arm_table(arms), ""]
    out += ["## Metric under the good and the bad line", "", *side_table(arms), ""]
    out += ["## Typical failures", "", *failure_table(arms), ""]
    for name in arms:
        out += [f"## Examples: {name}", "", *examples(run / name, args.examples, args.seed)]
    print("\n".join(out))


if __name__ == "__main__":
    main()
