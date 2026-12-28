"""Secondary analyses from the same runs, with no model selection on test outcomes."""

import argparse
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from ocd_bench import metrics
from ocd_bench.store import read_json, write_json
from patientrsi.evaluate import REFERENCES, design
from patientrsi.protocol import ROOT, SEEDS

from .acl_stats import aggregate, paired, read_part, subsamples
from .acl_tables import (
    BASELINES,
    NAMES,
    PRIMARY,
    SECONDARY,
    fmt,
    load_runs,
    number,
    pattern_counts,
    read,
    row,
    table,
    write,
)
from .rephrasing import match

PROBE_SEED = 4093


def names(m):
    return [m] if m in REFERENCES else [f"{m}-{s}" for s in SEEDS]


def uncertainty(values):
    x = np.array(values)
    rng = np.random.default_rng(PROBE_SEED)
    draws = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()), ci=np.quantile(draws, [0.025, 0.975]).tolist())


def style(methods):
    stats, lines, by_case = {}, [], {}
    for m in methods:
        data = [read_json(ROOT / "summary/dev/style" / (n + ".json")) for n in names(m)]
        assert all(x["n"] == 9216 and x["cases"] == 24 for x in data)
        assert all(x["styles"] == data[0]["styles"] for x in data)
        cases = np.mean([r["per_case"] for r in data], axis=0)
        by_case[m] = cases
        cm = np.sum([np.array(r["confusion"]) for r in data], axis=0)
        recall = np.diag(cm) / cm.sum(axis=1)
        assert np.isclose(recall.mean(), cases.mean())
        stats[m] = uncertainty(cases) | dict(recall=recall.tolist(), categories=data[0]["styles"])
        lines.append(row([NAMES[m], fmt(cases.mean()), *(fmt(v) for v in recall)]))
    assert data[0]["styles"] == ["direct", "reserved", "irritable", "pleasing"]
    ours = methods[-1]
    gap = uncertainty(by_case[ours] - by_case["vanilla"])
    stats[ours]["difference_vs_vanilla"] = gap
    lo, hi = gap["ci"]
    table(
        "style",
        r"Speaking style recall on 24 development cards (\%). Chance is 25\%. "
        rf"{NAMES[ours]} minus Vanilla GRPO is ${gap['mean'] * 100:+.2f}$ points "
        rf"(paired 95\% interval ${lo * 100:.2f}$ to ${hi * 100:.2f}$).",
        "lrrrrr",
        ["Patient", "Avg.", "Dir.", "Res.", "Irr.", "Pls."],
        lines,
        space=2.0,
        pos=None,
    )
    return stats


def same_line_rate(name, groups, threshold):
    """Compare draws from an identical input, then replace one draw set by a paraphrase."""
    rows = {r["item_id"]: r for part in ("core", "slots") for r in read_part("dev", name, part, PRIMARY)}
    same, different = defaultdict(list), defaultdict(list)
    for orig, left, right in groups:
        pid = orig["patient_id"]
        for side, control in (("a", left), ("b", right)):
            x = rows[orig["item_id"]]["m_" + side]
            ctrl = rows[control["item_id"]]
            same[pid].append(abs(metrics.ps(x, ctrl["m_a"], 1) - 0.5) > threshold)
            different[pid].append(abs(ctrl["ps"] - 0.5) > threshold)
    for data in (same, different):
        assert len(data) == 60 and all(len(counts) == 12 for counts in data.values())
    return {p: mean(v) for p, v in same.items()}, {p: mean(v) for p, v in different.items()}


def robustness(methods):
    data, lines = {}, []
    groups = match(design("dev", "core")[1] + design("dev", "slots")[1])
    for m in methods:
        dev = load_runs("dev", m, PRIMARY, "full")
        delta = [r["delta_by_patient"] for r in dev]
        zero = [{p: 0.0 for p in r} for r in delta]
        stats = paired(delta, zero)
        assert stats["n"] == 60
        data[m] = stats
        a = aggregate(dev)
        same, different = zip(
            *(same_line_rate(name, groups, r["threshold"]) for name, r in zip(names(m), dev, strict=True)), strict=True
        )
        assert all(np.isclose(mean(x.values()), r["OR_slot"]) for x, r in zip(different, dev, strict=True))
        stats["same_line"] = mean(mean(x.values()) for x in same)
        stats["OR_difference"] = paired(different, same)
        stats["OR_same_by_seed"] = [mean(x.values()) for x in same]
        lines.append(
            row(
                [
                    NAMES[m],
                    *(number(a, k) for k in ("DA", "redraw", "rephrase")),
                    fmt(stats["delta"], signed=True),
                    fmt(stats["same_line"]),
                    number(a, "OR_slot"),
                ]
            )
        )
    table(
        "wording",
        r"Matched development tests (\%). Original DA, independent draws at the original lines, "
        r"and DA after rewording both lines. $\Delta$ compares rewording with redraws in points. "
        r"The last columns give OR for identical lines (Same) and paraphrases (Para.).",
        "lrrrrrr",
        ["Patient", "Orig.", "New", "Both", r"$\Delta$", "Same", "Para."],
        lines,
        space=1.6,
    )
    return data


def sensitivity(methods):
    data, lines = {}, []
    for m in methods:
        key = ROOT / "summary" / "sensitivity" / f"{m}.json"
        runs = [subsamples(read_part("test", n, "core", PRIMARY)) for n in names(m)]
        means = [mean(x[k]["mean"] for x in runs) for k in (1, 2, 4, 8)]
        deviations = [mean(x[k]["sd"] for x in runs) for k in (1, 2, 4)]
        assert np.isclose(means[-1], mean(r["DA"] for r in load_runs("test", m)))
        write_json(key, runs)
        data[m] = dict(means=means, deviations=deviations)
        lines.append(row([NAMES[m], *(fmt(v) for v in means), *(f"{100 * d:.2f}" for d in deviations)]))
    table(
        "k_sensitivity",
        r"DA (\%) using $K=1,2,4,8$ draws. The last three columns report the SD in points "
        r"across 128 redraws without replacement, averaged over runs.",
        "lrrrrrrr",
        ["Patient", "1", "2", "4", "8", r"$s_1$", r"$s_2$", r"$s_4$"],
        lines,
        star=True,
        pos="p",
    )
    return data


def times(costs):
    body, runs = [], []
    for m, data in costs.items():
        hours = {d["seed"]: d["elapsed"] / 3600 for d in data}
        elapsed = list(hours.values())
        assert all(d["steps"] == 125 and d["replies"] == 32000 for d in data)
        body.append(
            row(
                [
                    NAMES[m],
                    *[f"{hours[s]:.2f}" if s in hours else "--" for s in SEEDS],
                    f"{mean(elapsed):.2f}",
                    f"{stdev(elapsed):.3f}" if len(elapsed) > 1 else "--",
                ]
            )
        )
        for d in data:
            runs.append(
                row(
                    [
                        NAMES[m],
                        str(d["seed"]),
                        *(f"{d[k] / 60:.1f}" for k in ("startup", "generation", "judging", "other_training")),
                        f"{d['tokens'] / 1e6:.2f}",
                        f"{d['peak']:.1f}",
                    ]
                )
            )
    table(
        "hours",
        r"Hours on one H100 per training run. Columns 1--3 index seeds in order. "
        r"Online runs also use a shared reader. Data preparation and evaluation are excluded.",
        "lrrrrr",
        ["Patient", "1", "2", "3", "Mean", "SD"],
        body,
        space=2.5,
    )
    table(
        "stage_times",
        r"Per-run elapsed minutes. Scoring includes time queued at the shared judge. "
        r"Training includes the optimizer, policy synchronization, logging and checkpoints. "
        r"Tokens are TRL's logged counts in millions, including prompts. "
        r"Peak is the maximum PyTorch allocation on the policy GPU in GiB.",
        "llrrrrrr",
        ["Patient", "Seed", "Setup", "Generate", "Score", "Train", "Tokens", "Peak"],
        runs,
        star=True,
        space=4,
    )


def controls(costs, method):
    data = costs[method]
    signals = [x["signals"] for x in data]
    assert all(s["n"] == 1600 for s in signals)
    out = {}
    for label in ("active", "anchored", "active_after", "active_controls", "binary_shift_only"):
        out[label] = mean(s[label] for s in signals)
    out["binary_by_k"] = {k: mean(s["binary_by_k"][str(k)] for s in signals) for k in (1, 2, 4, 8)}
    return out


def replication(methods):
    """Individual endpoints and the exact denominator of the missing-verdict diagnostic."""
    rows, checks, unknown = [], 0, 0
    for m in methods:
        for n in names(m):
            meta = read_json(ROOT / "verification/test" / PRIMARY / "core" / (n + ".json"))
            test = read("test", n)
            assert meta["cases"] == 240 and meta["audits"] == 3360 and meta["replies"] == 26880
            checks += meta["audits"]
            unknown += meta["unparsed"]
            if m in REFERENCES:
                continue
            dev = read("dev", n)
            cols = [fmt(test[k], k) for k in ("DA", "OR", "F", "distinct", "copy")]
            extremes = [count for f in ("R5", "R7", "R8") for count in pattern_counts(test, f)[2:4]]
            rows.append(row([NAMES[m], n.split("-")[-1], fmt(dev["DA"]), *cols, meta["unparsed"], *extremes]))
    assert checks == 53760 and len(rows) == 12
    table(
        "replication",
        r"Final checkpoints by training seed. Dev reports DA on 60 development cases. The remaining measures "
        r"use 240 test cases. Missing counts unparsed case verdicts among 3,360 audits per run. "
        r"The last six columns count test cases with zero or all 16 replies labeled positive for each "
        r"behavior (Table~\ref{tab:patterns}).",
        "ll" + "r" * 13,
        ["Patient", "Seed", "Dev", "DA", "OR", "F", "Distinct/8", "Copy", "Missing", *(["0", "16"] * 3)],
        rows,
        star=True,
        space=1.5,
        pos="p",
    )
    write(
        "audit_count",
        rf"Across all 16 policies, {unknown:,} of {checks:,} test audits yielded no parseable verdict. "
        r"These are included in F as failures.",
    )
    return dict(audits=checks, missing=unknown)


def judge_differences(methods, split):
    out, lines = {}, []
    for m in methods:
        left = load_runs(split, m, PRIMARY)
        right = load_runs(split, m, SECONDARY)
        assert len(left) == len(right) == len(names(m))
        x, y = aggregate(left), aggregate(right)
        gap = paired([r["per_patient"] for r in left], [r["per_patient"] for r in right])
        out[m] = gap
        lines.append(
            row(
                [
                    NAMES[m],
                    number(x, "DA"),
                    number(y, "DA"),
                    fmt(gap["delta"], signed=True),
                    number(y, "OR"),
                    number(y, "F"),
                ]
            )
        )
    table(
        "judges",
        f"Two readings of identical {split} replies (\\%). "
        r"$\Delta$ is 14B minus 8B DA in points. OR and F are 8B readings.",
        "lrrrrr",
        ["Patient", "14B", "8B", r"$\Delta$", "OR", "F"],
        lines,
        space=1.9,
    )
    return out


def secondary_fidelity(methods, split="dev"):
    out, lines = {}, []
    draws = None
    for m in methods:
        logs = [read_json(ROOT / f"evaluation/{split}/{n}/core/vote/summary.json") for n in names(m)]
        for log in logs:
            if draws is None:
                draws = log["draws"]
            assert log["draws"] == draws and log["n"] == len(draws)
        result = aggregate(logs)
        out[m] = result
        lines.append(row([NAMES[m], *(number(result, k) for k in ("quick", "F", "agree"))]))
    table(
        "case_audit",
        rf"Case-error flags at {len(draws)} matched draw positions per {split} run (\%). "
        r"One prompt, multiple questions, and agreement between decisions.",
        "lrrr",
        ["Patient", "One", "Multi", "Agree"],
        lines,
        space=3,
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="paired")
    p.add_argument("--judges", choices=["test", "dev"], default="dev")
    p.add_argument("--audit", nargs="+", help="Subset of methods for the multi-question development audit")
    args = p.parse_args()
    methods = [*BASELINES, args.method]
    costs = read_json(ROOT / "summary/timing.json")
    times(costs)
    info = dict(
        coverage=replication(methods),
        style=style(methods),
        wording=robustness(methods),
        k=sensitivity(methods),
        signals=controls(costs, args.method),
        judge_differences=judge_differences(methods, args.judges),
        case_audit=secondary_fidelity(args.audit or methods, "dev"),
    )
    write_json(ROOT / "summary/appendix.json", info)


if __name__ == "__main__":
    main()
