"""Verify shared development draws, then contrast behavior rates within cases and across policies."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from ocd_bench import config, metrics, readings, sampling, store
from ocd_bench import counterfactual as cf

FAMILIES = {"R5": ("paraphrase", "alarm", "disapproval"), "R8": ("numeral", "other")}


def verify(cfg, folder, items, cards, arm, reader):
    base = folder / arm
    target = folder / reader / arm
    prompts, rows = cf.plan_draws(cfg, cfg["arms"][arm], items, cards)
    draws = sampling.sample(None, "", rows, cfg["decoding"]["eval"], base / "draws", cfg["inference"]["stage_chunk"])
    lookup = {(r["item_id"], r["side"], r["k"]): r for r in draws}
    if len(lookup) != len(rows) or len(draws) != len(rows):
        raise ValueError("Incomplete or duplicate draws")
    replies = store.read_jsonl(target / "replies.jsonl")
    answers = {r["reply"]: r["answers"] for r in store.read_jsonl(target / "answers.jsonl")}
    records = store.read_jsonl(target / "records.jsonl")
    if sampling.records(items, cards, replies, answers) != records:
        raise ValueError("Labels do not reproduce records")
    if reader and (store.file_digest(target / "replies.jsonl") != store.file_digest(base / "replies.jsonl")):
        raise ValueError("Readers saw different samples")
    repeated = {}
    rates = defaultdict(dict)
    flags = Counter()
    for rec, it in zip(records, items, strict=True):
        family, pid, edit = it["base_family"], it["patient_id"], it["meta"]["edit"]
        case = rates[family].setdefault(pid, {})
        for s, name in (("a", "reference"), ("b", edit)):
            source = it["meta"]["source"] if s == "a" else it["item_id"]
            if len(rec["replies_" + s]) != cfg["k"]:
                raise ValueError("Wrong sample count")
            for j, index in enumerate(rec["replies_" + s]):
                draw = lookup[source, s, j]
                if dict(draw, item_id=it["item_id"]) != replies[index]:
                    raise ValueError("Reference draw mismatch")
                key = (source, s, j)
                label = answers.get(index)
                if key not in repeated:
                    flags["invalid"] += int(not readings.valid(draw))
                    if readings.valid(draw) and not label:
                        raise ValueError("Missing labels")
                    flags["unparsed_behavior"] += int(
                        any(v == "UNPARSED" for k, v in (label or {}).items() if not k.startswith("fidelity"))
                    )
                    flags["unfaithful"] += int(not rec["faithful"][(0 if s == "a" else cfg["k"]) + j])
                if repeated.setdefault(key, label) != label:
                    raise ValueError("Inconsistent labels for shared draws")
            value = mean(rec["m_" + s])
            if case.setdefault(name, value) != value:
                raise ValueError("Rates disagree for same reference")
    if set(repeated) != set(lookup) or len(prompts) * cfg["k"] != len(draws):
        raise ValueError("Some draws did not enter the analysis")
    if cf.report(items, records, cfg["bootstrap"], cfg["seed"]) != store.read_json(target / "summary.json"):
        raise ValueError("Summary does not reproduce")
    return rates, dict(flags, draws=len(draws))


def contrasts(family, base, trained, rounds, seed):
    if not base or base.keys() != trained.keys():
        raise ValueError("Need both policies on every case")
    names = ("reference", *FAMILIES[family])
    patients = sorted(base)
    for cohort in (base, trained):
        if any(set(group) != set(names) for group in cohort.values()):
            raise ValueError("Missing edit")
    table = {name: [mean(c[p][name] for p in patients) for c in (base, trained)] for name in names}
    results = {}
    for left, right in [(n, "reference") for n in names[1:]] + [(names[-2], names[-1])]:
        diffs = [[c[p][left] - c[p][right] for p in patients] for c in (base, trained)]
        diffs.append([y - x for x, y in zip(*diffs, strict=True)])
        results[f"{left}-{right}"] = [metrics.paired_interval(d, rounds, seed) for d in diffs]
    return {"patients": len(patients), "rates": table, "changes": results}


def audit(cfg, reader):
    cards, items = cf.build(cfg)
    source = Path(cfg["paths"]["runs"]) / cfg["run"]
    if store.read_json(source / "design.json") != {
        "input_hash": store.digest([cfg["_hash"], store.digest(items), store.digest(cards)]),
        "result": items,
    }:
        raise ValueError("Source changed")
    checks = store.read_json(source / "checks.json")
    if [r["item_id"] for r in checks] != [i["item_id"] for i in items]:
        raise ValueError("Mismatched checks")
    admitted = cf.complete_groups(items, {r["item_id"]: r for r in checks})
    sources, counts = {}, {}
    for arm in cfg["counterfactual"]["arms"]:
        sources[arm], counts[arm] = verify(cfg, source, admitted, cards, arm, reader)
    report = {
        "inputs": len(items),
        "admitted": len(admitted),
        "counts": counts,
        "people": len({r["patient_id"] for r in admitted}),
    }
    for family in {r["base_family"] for r in admitted}:
        report[family] = contrasts(
            family, sources["qwen3_4b"][family], sources["grpo"][family], cfg["bootstrap"], cfg["seed"]
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--second", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(config.load(args.config), "reread-14b" if args.second else ""), indent=2, sort_keys=True))
