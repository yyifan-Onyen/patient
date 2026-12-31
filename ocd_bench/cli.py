"""Command line for building the benchmark: ``bash scripts/run.sh ocd_bench <stage> <config.yaml> [options]``.

Stages: assign (balanced writing assignments), lint (rule checks and balance of authoring bundles), build (check and
write a bench split), check (judge checks of pairs and prefixes), privacy (8-gram overlap with real sessions; prints
counts and synthetic ids only).
"""

import argparse
import json
from pathlib import Path
from typing import Any

from ocd_bench import assign, bench, checks, privacy
from ocd_bench import config as configuration
from ocd_bench.inference.client import Workers
from ocd_bench.store import read_json, write_json


def run_dir(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["runs"]) / config["run"]


def cmd_build(config: dict[str, Any], args: argparse.Namespace) -> Any:
    return bench.build(config, args.split)


def cmd_assign(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """Write the balanced writing assignments of a split next to its authoring batches (never overwritten)."""
    folder = Path(config["paths"]["data"]) / "authoring" / config["bench"]["version"] / args.split
    path = folder / "assignments.json"
    if path.exists():
        raise FileExistsError(f"{path} exists")
    themes = read_json(Path(config["repo"]) / "ocd_bench" / "generation" / "themes.json")
    nulls = read_json(Path(config["repo"]) / "ocd_bench" / "spec" / "card_template.json")["nulls_per_patient"]
    rows = assign.assignments(args.split, args.count, int(nulls[args.split]), themes, int(config["seed"]))
    write_json(path, rows)
    return {"path": str(path), "patients": len(rows)}


def cmd_lint(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """Rule problems and balance counts of the authoring bundles of a split, without building anything."""
    folder = Path(config["paths"]["data"]) / "authoring" / config["bench"]["version"] / args.split
    bundles = json.loads(Path(args.batch).read_text()) if args.batch else bench.load_bundles(folder)
    return {"bundles": len(bundles), "problems": bench.check_split(bundles, args.split), **bench.balance(bundles)}


def cmd_check(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """Judge checks of a built split, or with --batch of authoring batch files that are not built yet."""
    cards, items = split_or_batches(config, args)
    folder = run_dir(config) / f"checks-{args.split}"
    workers = Workers(config, run_dir(config))
    try:
        chunk = int(config["inference"]["stage_chunk"])
        params = config["decoding"]["judge"]
        flags = config["checks"]["reason"].items()  # a flag is True / False or a list of families
        reason = {kind: flag if isinstance(flag, list) else bool(flag) for kind, flag in flags}
        results = checks.check_pairs(workers, config["judge"], items, cards, params, folder / "labels", chunk, reason)
        card_failed = checks.check_cards(workers, config["judge"], cards, params, folder / "card-labels", chunk, reason)
    finally:
        workers.stop_all()
    summary = {
        "pass_rates": checks.pass_rates(results),
        "failed": [r for r in results if not r["passed"]],
        "cards_failed": card_failed,
    }
    write_json(folder / "results.json", results)
    write_json(folder / "summary.json", summary)
    return {"pass_rates": summary["pass_rates"], "cards_failed": card_failed}


def split_or_batches(config: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Cards and items of a built split, or with --batch of comma-separated authoring batch files not built yet."""
    if args.batch:
        bundles = [b for path in args.batch.split(",") for b in json.loads(Path(path).read_text())]
        return bench.assemble_all(bundles, args.split)
    return bench.load(config, args.split)


def cmd_privacy(config: dict[str, Any], args: argparse.Namespace) -> Any:
    cards, items = split_or_batches(config, args)
    real, stats = privacy.real_ngrams(Path(p) for p in config["privacy"]["real_dirs"])
    hits = privacy.overlaps(privacy.synthetic_texts(cards, items), real)
    report = {"split": args.split, "real": stats, "overlapping_synthetic_ids": hits, "overlaps": sum(hits.values())}
    write_json(run_dir(config) / f"privacy-{args.split}.json", report)
    return report


COMMANDS = {"assign": cmd_assign, "lint": cmd_lint, "build": cmd_build, "check": cmd_check, "privacy": cmd_privacy}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ocd_bench", description=__doc__)
    parser.add_argument("stage", choices=sorted(COMMANDS))
    parser.add_argument("config")
    parser.add_argument("--split", default="dev", choices=bench.SPLITS)
    parser.add_argument("--batch", help="lint: only this batch file; check, privacy: comma-separated batch files")
    parser.add_argument("--count", type=int, help="assign: number of patients")
    parser.add_argument("--run", help="output folder name under runs/ (default: the config's run)")
    args = parser.parse_args(argv)
    config = configuration.load(args.config)
    config["run"] = args.run or config.get("run")
    result = COMMANDS[args.stage](config, args)
    print(json.dumps(result, indent=1, ensure_ascii=False, default=str))
