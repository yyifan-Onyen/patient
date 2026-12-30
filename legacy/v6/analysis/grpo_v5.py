"""All five final checkpoints under the main v5 development protocol, with the other 40 shown separately."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from analysis.compare import paired
from analysis.grpo_variants import VARIANTS, load_records, summarize, verify_eval
from analysis.performance import diversity, own_eta
from analysis.variant_table import LABEL, row
from ocd_bench import bench, config, metrics, sampling, store

COHORTS = {"main": (60, 1105, 351), "outside": (40, 725, 231)}


def filtered(records, exclusions, selection, outside):
    return [r for r in records if r["item_id"] not in exclusions and (not outside or r["patient_id"] not in selection)]


def faithful_counts(records, replies):
    """Per patient, count unique texts per side, excluding a text if any occurrence failed there."""
    counts = defaultdict(list)
    for record in records:
        for branch, side in enumerate(("a", "b")):
            indices = record[f"replies_{side}"]
            passed = record["faithful"][8 * branch : 8 * (branch + 1)]
            if len(indices) != 8 or len(passed) != 8:
                raise ValueError("Expected eight draws per side")
            texts, failed = set(), set()
            for j, (index, ok) in enumerate(zip(indices, passed, strict=True)):
                draw = replies[index]
                if (draw["item_id"], draw["side"], draw["k"]) != (record["item_id"], side, j):
                    raise ValueError("Misaligned fidelity flag")
                text = draw["text"].strip()
                texts.add(text)
                if not ok:
                    failed.add(text)
            counts[record["patient_id"]].append(len(texts - failed))
    return counts


def compare_counts(counts, reference, perf):
    if {p: len(v) for p, v in counts.items()} != {p: len(v) for p, v in reference.items()}:
        raise ValueError("Different patient or branch counts")
    patients = sorted(counts)
    totals = {p: sum(counts[p]) - sum(reference[p]) for p in patients}
    size = sum(map(len, counts.values()))
    rng = random.Random(perf["seed"])
    draws = []
    for _ in range(perf["rounds"]):
        sample = rng.choices(patients, k=len(patients))
        draws.append(sum(totals[p] for p in sample) / sum(len(counts[p]) for p in sample))
    return {
        "mean": sum(map(sum, counts.values())) / size,
        "diff": sum(totals.values()) / size,
        "ci95": [metrics.quantile(draws, q) for q in (0.025, 0.975)],
    }


def compare(data, folders, perf, seeds, name):
    base, original = data["base"], data["original"]
    eta = own_eta(base)
    n, pairs, contrasts = COHORTS[name]
    if (
        len({r["patient_id"] for r in original}) != n
        or len(original) != pairs
        or sum(r["family"] != "R0" for r in original) != contrasts
    ):
        raise ValueError("Unexpected v5 comparison set")
    out = {"patients": n, "pairs": pairs, "contrasts": contrasts, "eta": eta, "arms": {}}
    reference = faithful_counts(original, store.read_jsonl(folders["original"] / "replies.jsonl"))
    for key, records in data.items():
        if [r["item_id"] for r in records] != [r["item_id"] for r in original]:
            raise ValueError("Different development cases")
        report = metrics.summarize(records, eta)
        distinct, copy = diversity(folders[key], records, perf["copy_patients"])
        counts = faithful_counts(records, store.read_jsonl(folders[key] / "replies.jsonl"))
        comparison = paired(records, original, eta, eta, perf["rounds"], perf["seed"])
        for k in ("DA", "OR", "F"):
            if abs(report[k] - metrics.summarize(original, eta)[k] - comparison[k]["diff"]) > 1e-10:
                raise ValueError("Paired point differs from aggregate score")
        out["arms"][key] = {
            "seed": seeds.get(key),
            **{k: report[k] for k in ("DA", "OR", "F", "PS", "sides")},
            "distinct": distinct,
            "faithful_distinct": compare_counts(counts, reference, perf),
            "copy": copy,
            "paired_vs_full": comparison,
        }
    if {"original", "seed2", "seed3"} <= set(data):
        values = [out["arms"][k]["DA"] for k in ("original", "seed2", "seed3")]
        out["seed_DA"] = {"mean": mean(values), "sample_sd": stdev(values)}
    return out


def evaluate(partial=False):
    cfg = config.load("legacy/v5/configs/dev_v5_variants_567.yaml")
    perf_cfg = config.load("legacy/v5/configs/performance.yaml")
    perf = perf_cfg["performance"]
    runs = Path(cfg["paths"]["runs"])
    root = runs / cfg["run"]
    if cfg["split"] != "dev" or cfg["bench"]["version"] != "v5" or cfg["k"] != 8 or cfg["seed"] != 20261207:
        raise ValueError("Only the original v5 development evaluation is supported")
    cards, items = bench.load(cfg, "dev")
    selected = set(bench.load(perf_cfg, "dev")[0])
    exclusions = set(Path(perf["dev_v5_exclude"]).read_text().split())
    if len(selected) != 20 or not selected < set(cards) or len(exclusions) != 35:
        raise ValueError("Changed selection split or exclusions")
    study = summarize(partial)
    if not partial:
        design = store.read_json(root / "design.json")
        if design != {"input_hash": store.digest([cfg["_hash"], study]), "result": list(VARIANTS)}:
            raise ValueError("Study and v5 evaluation disagree")
    seeds = {k: arm["seed"] for k, arm in study["arms"].items()}
    folders = {
        "base": runs / perf["arms"][perf["reference"]]["v5"],
        "original": runs / perf["arms"][perf["ours"]]["v5"],
    }
    pending = []
    for name in VARIANTS:
        if partial and not (root / name / "arm.json").is_file():
            pending.append(name)
            continue
        folders[name] = root / name
    data, hashes = {}, {}
    plan, judges = sampling.reading_plan(cfg)
    for name, folder in folders.items():
        info = store.read_json(folder / "arm.json")
        key = {"base": "qwen3_4b", "original": "grpo"}.get(name, name)
        expected = {
            "arm": key,
            **cfg["arms"][key],
            "judge": cfg["judge"],
            "split": "dev",
            "readings": plan,
            "judges": judges,
        }
        if info != expected:
            raise ValueError(f"Wrong model, prompt, split or readings for {name}")
        data[name] = load_records(folder, items, cfg["k"])
        verify_eval(folder, cfg, cards, items, data[name])
        hashes[name] = store.file_digest(folder / "records.jsonl")
    result = {"pending": pending, "records_sha256": hashes}
    for cohort in COHORTS:
        subset = {k: filtered(v, exclusions, selected, cohort == "outside") for k, v in data.items()}
        result[cohort] = compare(subset, folders, perf, seeds, cohort)
    return result


def markdown(data):
    if data["pending"]:
        raise ValueError("One or more v5 evaluations are missing")
    out = [
        "# 在原主表与未参与选择的病例上复评 GRPO",
        "",
        "计划在看到前两组 20 例结果后增加。所有模型使用最后一步权重，没有按结果挑选。"
        "沿用 v5 开发集、原主表的排除清单、提示、采样参数和训练评委。"
        "两张表的病例有重叠，均为探索性分析。保留测试集未作推理。",
        "",
        "每个分组的过度反应阈值由该分组内的原始 Qwen3-4B 估计，所有训练模型共用。"
        "DA、OR、F 用百分比，后三列以百分点给出相对首行的差与配对 95% 患者重抽样区间，重抽样 2,000 次。"
        "每个方法的不同文本数按每侧八次采样计算。详见[训练协议](2026-12-14_free_generation.md#6-等预算-grpo-重训)。",
    ]
    for key in COHORTS:
        group = data[key]
        out.extend(
            [
                "",
                f"## {group['patients']} 名患者，{group['pairs']} 对，其中 {group['contrasts']} 对方向题",
                "",
                f"共用阈值为 {group['eta']:.3f}。未训练模型的 DA 为 {100 * group['arms']['base']['DA']:.1f}%。",
                "",
                "| 训练 | 种子 | DA | OR | F | 不同文本数 | ΔDA | ΔOR | ΔF |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *(row(n, group["arms"][n], False) for n in LABEL),
                "",
                f"完整方案三次训练的 DA 均值为 {100 * group['seed_DA']['mean']:.1f}%，"
                f"样本标准差为 {100 * group['seed_DA']['sample_sd']:.2f} 个百分点。",
            ]
        )
        full = group["arms"]["original"]["faithful_distinct"]
        removed = group["arms"]["no_veto"]["faithful_distinct"]
        lo, hi = removed["ci95"]
        out.extend(
            [
                "",
                "在首个复评结果出来后追加了多样性分析。在每侧八条采样中，只要某一文本有一次未通过保真检查，"
                "就不计该文本。分母包含全部分支，未补采样。完整方案和无保真否决平均分别保留 "
                f"{full['mean']:.2f} 和 {removed['mean']:.2f} 种文本。"
                f"后者减前者为 {removed['diff']:+.2f} [{lo:.2f}, {hi:.2f}] 种。",
            ]
        )
        out.extend(
            [
                "",
                "下表按医生说法分别列出 R5 的披露率、R7 的澄清率和 R8 的纠正率，单位均为百分比。",
                "",
                "| 训练 | 种子 | 正常化 | 评判 | 日常用语 | 术语 | 准确复述 | 错误复述 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, (_, label) in LABEL.items():
            arm = group["arms"][name]
            cells = [label, str(arm["seed"])]
            for family in ("R5", "R7", "R8"):
                cells.extend(f"{100 * arm['sides'][family][s]:.1f}" for s in ("good", "bad"))
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.partial)
    if not args.partial:
        cfg = config.load("legacy/v5/configs/dev_v5_variants_567.yaml")
        store.write_json(Path(cfg["paths"]["runs"]) / cfg["run"] / "comparison.json", result)
        Path("docs/experiment/2026-12-14_grpo_v5.md").write_text(markdown(result))
    print(json.dumps(result, indent=2))
