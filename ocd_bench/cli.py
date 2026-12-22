"""Command line: ``python -m ocd_bench <stage> <config.yaml> [options]`` (run through ``bash scripts/run.sh``).

Stages: assign (balanced writing assignments), lint (rule checks and balance of authoring bundles), build (check and
write a bench split), check (judge checks of pairs and prefixes), readtest (judge readings on constructed answers),
privacy (8-gram overlap with real sessions; prints counts and synthetic ids only), hrule (H_rule sheets and scoring),
corecheck (§4.2 human confirmation sheets and scoring), evaluate (any patient model on a split),
counterfactual (build matched dev edits), counterfactual-eval (check and evaluate those edits).
"""

import argparse
import json
from pathlib import Path
from typing import Any

from ocd_bench import (
    annotation,
    assign,
    bench,
    checks,
    counterfactual,
    downstream,
    evaluate,
    hread,
    likert,
    privacy,
    readtest,
    report,
    sampling,
)
from ocd_bench import config as configuration
from ocd_bench.inference.client import Workers
from ocd_bench.store import read_json, read_jsonl, write_json, write_jsonl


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


def cmd_readtest(config: dict[str, Any], args: argparse.Namespace) -> Any:
    cards, items = bench.load(config, config["readtest"]["split"])
    path = Path(args.cases or config["readtest"]["cases"])
    cases = read_json(path)
    folder = run_dir(config) / f"readtest-{path.stem}"
    plan, judges = sampling.reading_plan(config)
    workers = Workers(config, run_dir(config))
    try:
        result = readtest.run(
            workers,
            judges,
            cases,
            {it["item_id"]: it for it in items},
            cards,
            config["decoding"]["judge"],
            folder / "labels",
            int(config["inference"]["stage_chunk"]),
            plan,
        )
    finally:
        workers.stop_all()
    result["plan"] = plan
    result["judges"] = judges
    write_json(folder / "result.json", result)
    return result["readings"]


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


def cmd_hrule(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """Write the H_rule sheets and key; score them once both answer files exist in the same folder."""
    _, items = bench.load(config, args.split)
    seed = int(config["seed"])
    chosen = annotation.sample_pairs(items, int(config["annotation"]["per_family"]), seed)
    identify, direction_rows, key = annotation.h_rule_sheets(chosen, seed)
    folder = run_dir(config) / f"h_rule-{args.split}"
    write_json(folder / "sheet_identify.json", identify)
    write_json(folder / "sheet_direction.json", direction_rows)
    write_json(folder / "key.json", key)
    answers_i, answers_d = folder / "answers_identify.json", folder / "answers_direction.json"
    if not (answers_i.exists() and answers_d.exists()):
        return {"sheets": str(folder), "lines": len(identify), "pairs": len(direction_rows)}
    result = annotation.score_h_rule(key, read_json(answers_i), read_json(answers_d))
    write_json(folder / "result.json", result)
    return result


def existing(sources: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """The sources whose evaluation exists (a PatientRSI run that stopped early has fewer rounds) and the rest."""
    found = {name: f for name, f in sources.items() if (Path(f) / "records.jsonl").exists()}
    return found, [name for name in sources if name not in found]


def cmd_likert(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """GOAL §4.5(b): the config's judge gives a holistic Likert realism score to every reply of the roundcheck pairs
    (``likert.key``: its key.json) in each round (``likert.sources``: round -> evaluation folder); writes per-pair
    records with the Likert PS (a judge for ``roundcheck.judges``) and the score distribution per round."""
    cards, bank = bench.load(config, config["split"])
    items = {it["item_id"]: it for it in bank}
    ids = sorted({e["item_id"] for e in read_json(Path(config["likert"]["key"])).values()})
    workers = Workers(config, run_dir(config))
    sources, skipped = existing(config["likert"]["sources"])
    out: dict[str, Any] = {"skipped": skipped}
    try:
        for name, source in sources.items():
            records = read_jsonl(Path(source) / "records.jsonl")
            rows = likert.pair_rows(items, cards, records, read_jsonl(Path(source) / "replies.jsonl"), ids)
            folder = run_dir(config) / name
            scores = likert.rate(config, workers, rows, folder / "ratings")
            write_jsonl(folder / "records.jsonl", likert.pair_records(rows, scores, items))
            write_jsonl(
                folder / "scores.jsonl",
                [{"item_id": r["item_id"], "side": r["side"], "score": x} for r, x in zip(rows, scores, strict=True)],
            )
            out[name] = likert.saturation(scores)
            write_json(folder / "summary.json", out[name])
    finally:
        workers.stop_all()
    return out


def cmd_roundcheck(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """GOAL §4.5(b): the blind core-check sheet over the same development pairs in every PatientRSI round
    (``roundcheck.sources``: round -> J_train evaluation folder); with answers.json, DA per round for the annotator,
    J_train and the ``roundcheck.judges`` (judge -> round -> evaluation folder of the same replies)."""
    rc = config["roundcheck"]
    sources, skipped = existing(rc["sources"])
    rounds = {
        name: (read_jsonl(Path(f) / "records.jsonl"), read_jsonl(Path(f) / "replies.jsonl"))
        for name, f in sources.items()
    }
    sheet, key = annotation.rounds_sheet(rounds, int(rc["per_family"]), int(config["seed"]))
    target = run_dir(config)
    write_json(target / "sheet.json", sheet)
    write_json(target / "key.json", key)
    answers = target / "answers.json"
    if not answers.exists():
        return {"sheet": str(target), "rounds": list(rounds), "skipped": skipped}
    others = {
        judge: {
            name: {r["item_id"]: r["ps"] for r in read_jsonl(Path(f) / "records.jsonl") if "ps" in r}
            for name, f in existing(by)[0].items()
        }
        for judge, by in rc.get("judges", {}).items()
    }
    result = annotation.score_rounds(key, read_json(answers), others)
    write_json(target / "result.json", result)
    return result


def cmd_corecheck(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """GOAL §4.2 human confirmation for each evaluated arm named by --arm: write sheet and key; score answers."""
    out = {}
    for arm in args.arm or []:
        folder = evaluate.arm_dir(config, arm)
        records, replies = read_jsonl(folder / "records.jsonl"), read_jsonl(folder / "replies.jsonl")
        eta = float(read_json(folder / "summary.json")["result"]["eta"])
        per_family = int(config["annotation"]["core_per_family"])
        sheet, key = annotation.core_check_sheet(records, replies, per_family, eta, int(config["seed"]))
        target = folder / "core_check"
        write_json(target / "sheet.json", sheet)
        write_json(target / "key.json", key)
        answers = target / "answers.json"
        out[arm] = annotation.score_core_check(key, read_json(answers)) if answers.exists() else str(target)
        if answers.exists():
            write_json(target / "result.json", out[arm])
    return out


def hread_pool(config: dict[str, Any], items: dict[str, Any]) -> list[dict[str, Any]]:
    """``hread.sources``: arm name -> folder with replies.jsonl and answers.jsonl (read by J_train)."""
    pool = []
    for name, folder in config["hread"]["sources"].items():
        answers = {row["reply"]: row["answers"] for row in read_jsonl(Path(folder) / "answers.jsonl")}
        pool += hread.pool_rows(name, read_jsonl(Path(folder) / "replies.jsonl"), answers, items)
    return pool


def cmd_hread(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """GOAL §4.3 H_read: ``hread.per_kind`` replies per reading from the source arms, read again by this config's
    judge (J_test); the blind sheet and the key; scored once answers.json exists in the same folder."""
    cards, bank = bench.load(config, args.split)
    items = {it["item_id"]: it for it in bank}
    folder = run_dir(config) / f"h_read-{args.split}"
    pool = hread_pool(config, items)
    chosen = hread.sample(pool, int(config["hread"]["per_kind"]), int(config["seed"]))
    plan, judges = sampling.reading_plan(config)
    requests = sampling.reading_rows(items, cards, chosen, plan)
    workers = Workers(config, run_dir(config))
    try:
        labels = sampling.read(
            workers,
            judges,
            requests,
            config["decoding"]["judge"],
            folder / "j_test",
            int(config["inference"]["stage_chunk"]),
        )
    finally:
        workers.stop_all()
    answers = sampling.answers_by_reply(requests, labels)
    for index, row in enumerate(chosen):
        row["j_test"] = hread.labels_of(items[row["item_id"]], answers.get(index))
    sheet, key = hread.sheets(chosen, items, cards)
    write_json(folder / "sheet.json", sheet)
    write_json(folder / "key.json", key)
    write_json(folder / "j_test.json", {"judges": judges, "readings": plan, "sources": config["hread"]["sources"]})
    done = folder / "answers.json"
    if not done.exists():
        counts = {kind: sum(r["kind"] == kind for r in chosen) for kind in hread.KINDS}
        return {"sheet": str(folder / "sheet.json"), "replies": len(sheet), "per_reading": counts, "pool": len(pool)}
    result = hread.score(key, read_json(done))
    write_json(folder / "result.json", result)
    return result


def cmd_report(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """GOAL §4.3 人工验证 at test: the annotator's sheets for the metrics J_test does not read reliably (``report``:
    families, the arms' evaluation folders, replies per side, patients drawn, fidelity sample per arm); with both
    answers files, the annotator's and J_test's PS and F over the same replies, and the annotator's records per arm."""
    rp = config["report"]
    cards, bank = bench.load(config, config["split"])
    items = {it["item_id"]: it for it in bank}
    folders = {name: Path(f) for name, f in rp["arms"].items()}
    arms = {name: read_jsonl(f / "replies.jsonl") for name, f in folders.items()}
    seed, target = int(config["seed"]), run_dir(config)
    patients = None if rp.get("patients") is None else int(rp["patients"])
    sheet, key = report.reading_sheet(arms, items, cards, list(rp["families"]), int(rp["per_side"]), seed, patients)
    fid_sheet, fid_key = report.fidelity_sheet(arms, items, cards, int(rp["fidelity_per_arm"]), seed)
    for name, (s, k) in {"reading": (sheet, key), "fidelity": (fid_sheet, fid_key)}.items():
        write_json(target / name / "sheet.json", s)
        write_json(target / name / "key.json", k)
    answers = {name: target / name / "answers.json" for name in ("reading", "fidelity")}
    if not all(a.exists() for a in answers.values()):
        return {"sheets": str(target), "groups": len(sheet), "replies": len(key), "fidelity": len(fid_key)}
    judge = {name: {r["reply"]: r["answers"] for r in read_jsonl(f / "answers.jsonl")} for name, f in folders.items()}
    records = report.reading_records(key, read_json(answers["reading"]), arms, items, cards, judge)
    for arm, by in records.items():
        write_jsonl(target / "reading" / arm / "records.jsonl", by["human"])
    flags = report.fidelity_flags(fid_key, read_json(answers["fidelity"]), arms, items, judge)
    result = report.summary(records, flags, int(config["bootstrap"]), seed)
    write_json(target / "result.json", result)
    return result


def cmd_downstream(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """GOAL §4.5(a): the therapist versions talk with each patient arm; gaps of the broken practices' outcomes."""
    return downstream.evaluate(config, args.arm or None)


def cmd_evaluate(config: dict[str, Any], args: argparse.Namespace) -> Any:
    summaries = evaluate.evaluate(config, args.arm or None)
    return {arm: {k: s[k] for k in ("DA", "PS", "OR", "F", "UC", "eta")} for arm, s in summaries.items()}


def cmd_counterfactual(config: dict[str, Any], args: argparse.Namespace) -> Any:
    """Build matched development edits, check admission, or run both admission and inference."""
    if args.split != "dev":
        raise ValueError("Counterfactual diagnostics are restricted to dev")
    if args.stage == "counterfactual-reread":
        return counterfactual.reread(config, args.arm)
    return counterfactual.run(
        config,
        args.stage == "counterfactual-eval",
        args.arm,
        check_only=args.stage == "counterfactual-check",
        draw_only=args.stage == "counterfactual-draw",
    )


COMMANDS = {
    "counterfactual": cmd_counterfactual,
    "counterfactual-check": cmd_counterfactual,
    "counterfactual-draw": cmd_counterfactual,
    "counterfactual-reread": cmd_counterfactual,
    "counterfactual-eval": cmd_counterfactual,
    "assign": cmd_assign,
    "lint": cmd_lint,
    "build": cmd_build,
    "check": cmd_check,
    "readtest": cmd_readtest,
    "privacy": cmd_privacy,
    "hrule": cmd_hrule,
    "corecheck": cmd_corecheck,
    "roundcheck": cmd_roundcheck,
    "likert": cmd_likert,
    "hread": cmd_hread,
    "evaluate": cmd_evaluate,
    "downstream": cmd_downstream,
    "report": cmd_report,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ocd_bench", description=__doc__)
    parser.add_argument("stage", choices=sorted(COMMANDS))
    parser.add_argument("config")
    parser.add_argument("--split", default="dev", choices=bench.SPLITS)
    parser.add_argument("--arm", action="append", help="evaluate only these arms (repeatable)")
    parser.add_argument("--batch", help="lint: only this batch file; check, privacy: comma-separated batch files")
    parser.add_argument("--count", type=int, help="assign: number of patients")
    parser.add_argument("--cases", help="readtest: case file (default: the config's readtest.cases)")
    parser.add_argument("--run", help="output folder name under runs/ (default: the config's run)")
    args = parser.parse_args(argv)
    config = configuration.load(args.config)
    config["run"] = args.run or config.get("run")
    result = COMMANDS[args.stage](config, args)
    print(json.dumps(result, indent=1, ensure_ascii=False, default=str))
