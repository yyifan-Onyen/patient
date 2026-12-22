"""Build and load versioned OCD-Bench files (GOAL §4.1).

Claude Code writes authoring bundles (one per synthetic patient) to ``<data>/authoring/<version>/<split>/batch-*.json``.
``build`` checks every bundle and pair of one split, then writes ``<data>/bench-<version>/{cards,items}-<split>.jsonl``
and ``manifest-<split>.json`` with the files' hashes. A built split is never rewritten: a corrected bench gets the next
version number (unchanged bundles are copied into the new version's authoring folder).
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ocd_bench.constraints import pair_problems
from ocd_bench.schema import assemble, bundle_problems
from ocd_bench.store import file_digest, read_json, read_jsonl, write_json, write_jsonl

SPLITS = ("dev", "test", "train")


def bench_dir(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["data"]) / f"bench-{config['bench']['version']}"


def load_bundles(folder: Path) -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    for path in sorted(folder.glob("batch-*.json")):
        bundles.extend(json.loads(path.read_text()))
    return bundles


def check_split(bundles: list[dict[str, Any]], split: str) -> dict[str, list[str]]:
    report: dict[str, list[str]] = {}
    seen: set[str] = set()
    for bundle in bundles:
        pid = bundle["patient_id"]
        problems = []
        if pid in seen:
            problems.append("duplicate patient_id")
        seen.add(pid)
        if not pid.startswith(f"{split}-"):
            problems.append(f"patient_id must start with {split}-")
        problems += bundle_problems(bundle, split)
        if not problems:
            _, items = assemble(bundle, split)
            problems += [f"{it['item_id']}: {p}" for it in items for p in pair_problems(it)]
        if problems:
            report[pid] = problems
    return report


def balance(bundles: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Counts that should be spread evenly within a split (GOAL §4.1 balance)."""
    out: dict[str, Counter[str]] = {k: Counter() for k in ("cell", "hidden", "homework", "gender", "null")}
    for b in bundles:
        card = b["card"]
        out["cell"][f"{card.get('dimension')}/{card.get('style')}"] += 1
        out["hidden"][str(card.get("hidden", {}).get("kind"))] += 1
        out["homework"][str(card.get("homework", {}).get("status"))] += 1
        out["gender"][str(card.get("profile", {}).get("gender"))] += 1
        for null in b.get("nulls", []):
            out["null"][f"{null.get('base_family')}/{null.get('pole')}"] += 1
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def build(config: dict[str, Any], split: str) -> dict[str, Any]:
    """Check and write one split of the configured bench version; returns its manifest (with problems, if any)."""
    out = bench_dir(config)
    manifest_path = out / f"manifest-{split}.json"
    if manifest_path.exists():
        raise FileExistsError(f"{manifest_path} exists; raise the bench version to change this split")
    bundles = load_bundles(Path(config["paths"]["data"]) / "authoring" / config["bench"]["version"] / split)
    manifest: dict[str, Any] = {"version": config["bench"]["version"], "split": split, "bundles": len(bundles)}
    report = check_split(bundles, split)
    if split in config["bench"].get("slot_nulls", []):  # GOAL §4.1 scale: every (family, pole) slot has a null pair
        for bundle in bundles:
            if "slot_nulls" not in bundle:
                report.setdefault(bundle["patient_id"], []).append("slot_nulls missing")
    if report or not bundles:
        manifest["problems"] = report or {"*": ["no bundles"]}
        return manifest
    cards, items = [], []
    for bundle in bundles:
        card, its = assemble(bundle, split)
        cards.append(card)
        items.extend(its)
    write_jsonl(out / f"cards-{split}.jsonl", cards)
    write_jsonl(out / f"items-{split}.jsonl", items)
    manifest.update(
        patients=len(cards),
        items=len(items),
        cards_sha256=file_digest(out / f"cards-{split}.jsonl"),
        items_sha256=file_digest(out / f"items-{split}.jsonl"),
    )
    write_json(manifest_path, manifest)
    return manifest


def assemble_all(bundles: list[dict[str, Any]], split: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Cards by patient id and items of authoring bundles that are not built yet (for checks while writing)."""
    cards, items = {}, []
    for bundle in bundles:
        card, its = assemble(bundle, split)
        cards[card["patient_id"]] = card
        items.extend(its)
    return cards, items


def load(config: dict[str, Any], split: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    folder = bench_dir(config)
    manifest = read_json(folder / f"manifest-{split}.json")
    for kind in ("cards", "items"):
        if file_digest(folder / f"{kind}-{split}.jsonl") != manifest[f"{kind}_sha256"]:
            raise RuntimeError(f"{kind}-{split}.jsonl does not match its manifest")
    cards = {c["patient_id"]: c for c in read_jsonl(folder / f"cards-{split}.jsonl")}
    return cards, read_jsonl(folder / f"items-{split}.jsonl")
