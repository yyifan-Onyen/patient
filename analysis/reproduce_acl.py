"""Rebuild the main tables and patient-paired intervals from the numerical readings."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

FAMILIES = ("R1", "R4", "R5", "R6", "R7", "R8")
METRICS = ("DA", *FAMILIES, "OR", "F", "Distinct/8", "Copy")
ETA = 0.12578125


def superiority(a, b, sign):
    d = sign * (a[:, None] - b)
    return ((d > 0).sum() + (d == 0).sum() / 2) / 64


def values(rows):
    if len(rows) != 7 or set(rows) != {*FAMILIES, "R0"}:
        raise ValueError("Expect one record per family and one control")
    ps = {}
    for f, row in rows.items():
        sign = int(row["sign"])
        if sign not in (-1, 1) or (f != "R0" and sign != (-1 if f in ("R7", "R8") else 1)):
            raise ValueError("Unexpected edit direction")
        a, b = [np.array([int(row[f"{s}{j}"]) for j in range(8)]) for s in "ab"]
        ps[f] = superiority(a, b, sign)
    family = [ps[f] for f in FAMILIES]
    null = abs(ps["R0"] - 0.5) > ETA
    flags, distinct, copied = [sum(int(r[k]) for r in rows.values()) for k in ("flags", "distinct", "copied")]
    return [np.mean(family), *family, null, flags / 14, distinct / 14, copied / 112]


def read_cases(file, n):
    runs = defaultdict(lambda: defaultdict(dict))
    with file.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            cases = runs[row["method"], int(row["seed"])]
            person, family = int(row["case"]), row["family"]
            if family in cases[person]:
                raise ValueError("Duplicate record")
            cases[person][family] = row
    for label, cases in runs.items():
        if set(cases) != set(range(1, n + 1)):
            raise ValueError("Missing cases")
        yield label, [cases[i] for i in sorted(cases)]


def calculate(file, n=240):
    return {label: np.array([values(c) for c in cases], dtype=float) for label, cases in read_cases(file, n)}


def branch_values(cases, family):
    """Means on a and b, their difference, and case proportions for the three focal behaviors."""
    a, b = [np.array([[int(case[family][f"{s}{j}"]) for j in range(8)] for case in cases]) for s in "ab"]
    result = [a.mean(), b.mean(), (a - b).mean()]
    if family in ("R1", "R6"):
        return np.array(result)
    if not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()):
        raise ValueError(f"Expected binary readings for {family}")
    if family != "R4":
        x, y = a.sum(axis=1), b.sum(axis=1)
        diff = (x - y) if family == "R5" else (y - x)
        parts = [diff > 0, diff < 0, x + y == 0, x + y == 16, (x == y) & (x > 0) & (x < 8)]
        if not np.all(np.sum(parts, axis=0) == 1):
            raise ValueError("Each case must be counted exactly once")
        result.extend(np.mean(parts, axis=1))
    return np.array(result)


def branches(file, n=240):
    return {label: {f: branch_values(cases, f) for f in FAMILIES} for label, cases in read_cases(file, n)}


def reword(file):
    result = {}
    calibration = []
    for label, cases in read_cases(file, 60):
        patients = []
        for case in cases:
            if set(case) != set(FAMILIES):
                raise ValueError("Expected six matched contrasts")
            scores = []
            for f in FAMILIES:
                row = case[f]
                s = -1 if f in ("R7", "R8") else 1
                a, b, new_a, new_b, para_a, para_b = [
                    np.array([int(row[f"{key}{j}"]) for j in range(8)]) for key in "abcdef"
                ]
                same = [abs(superiority(x, y, s) - 0.5) for x, y in [(a, new_a), (b, new_b)]]
                if label == ("4B", 0):
                    calibration.extend(same)
                nulls = [abs(superiority(x, y, s) - 0.5) > ETA for x, y in [(new_a, para_a), (new_b, para_b)]]
                orig, new, both = (superiority(x, y, s) for x, y in [(a, b), (new_a, new_b), (para_a, para_b)])
                scores.append([orig, new, both, both - new, np.mean(np.array(same) > ETA), np.mean(nulls)])
            patients.append(np.mean(scores, axis=0))
        result[label] = np.array(patients)
    if len(calibration) != 720 or abs(np.quantile(calibration, 0.95) - ETA) > 1e-12:
        raise ValueError("Threshold calibration failed")
    return result


def style_scores(blocks):
    """Leave out one patient at a time. Award tied predictions equal fractional credit."""
    if blocks.ndim != 4 or len(blocks) < 2 or blocks.shape[2] != 4:
        raise ValueError("Expected at least two cases and four assigned styles")
    centered = blocks - blocks.mean(axis=2, keepdims=True)
    per_case = []
    for i, test in enumerate(centered):
        train = centered[np.arange(len(blocks)) != i]
        means = train.mean(axis=(0, 1))
        scale = np.maximum(0.0001, train.std(axis=(0, 1, 2)))
        distances = np.stack([np.sum(((test - mu) / scale) ** 2, axis=-1) for mu in means], axis=-1)
        winners = distances == distances.min(axis=-1, keepdims=True)
        correct = winners.diagonal(axis1=1, axis2=2) / winners.sum(axis=-1)
        per_case.append(correct.mean(axis=0))
    return np.array(per_case)


def speaking(file):
    shape = (24, 12, 4, 17)
    data = defaultdict(lambda: np.full(shape, np.nan))
    with file.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            arr = data[row["method"], int(row["seed"])]
            index = tuple(int(row[k]) - 1 for k in ("case", "line", "style"))
            if any(i < 0 or i >= shape[j] for j, i in enumerate(index)) or np.isfinite(arr[index]).any():
                raise ValueError("Invalid or duplicate style row")
            arr[index] = [int(row[f"v{i}"]) / 8 for i in range(17)]
    if not data or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Incomplete speaking style data")
    return {key: style_scores(x) for key, x in data.items()}


def interval(case_means, seed=21):
    draws = np.random.default_rng(seed).integers(0, len(case_means), (10000, len(case_means)))
    return np.r_[case_means.mean(), np.quantile(case_means[draws].mean(axis=1), [0.025, 0.975])]


def resample(result, left, right):
    if sorted(s for m, s in result if m == left) != sorted(s for m, s in result if m == right):
        raise ValueError("Unmatched seeds")
    differences = [result[m, s][:, 0] - result[right, s][:, 0] for m, s in sorted(result) if m == left]
    return interval(np.mean(differences, axis=0))


def component_intervals(variants):
    comparisons = [(m, "Initial rule") for m, _ in variants if m != "Initial rule"]
    comparisons.extend([("More contrasts", "Zero control reward"), ("No case check", "Revised rule")])
    return {(a, b): resample(variants, a, b) for a, b in comparisons}


def main():
    results = calculate(Path(__file__).with_name("readings.csv"))
    if len(results) != 16:
        raise ValueError("Expected four references and twelve training runs")
    scale = np.array([1 if k == "Distinct/8" else 100 for k in METRICS])
    print("Method", *METRICS, "DA sample SD")
    for name in dict.fromkeys(m for m, _ in results):
        rows = [matrix.mean(axis=0) for (m, _), matrix in results.items() if m == name]
        sd = f"{np.std(rows, axis=0, ddof=1)[0] * 100:.2f}" if len(rows) > 1 else "--"
        print(name, *(f"{x:.2f}" for x in np.mean(rows, axis=0) * scale), sd)
    # Read the proposed method's display name from the CSV, including for older archives.
    (ours,) = {name for name, seed in results if seed} - {"SFT", "DPO", "Vanilla"}
    for ref in ("Vanilla", "DPO"):
        print(ours, "minus", ref, "points and 95% CI", np.round(resample(results, ours, ref) * 100, 3))
        diffs = [np.mean(results[m, s][:, 0] - results[ref, s][:, 0]) for m, s in sorted(results) if m == ours]
        print("Differences by seed", np.round(100 * np.array(diffs), 2))
    root = Path(__file__).parent
    rates = branches(root / "readings.csv")
    print("\nMethod Family A B A-B [Expected Reverse None All MixedTie]")
    for name in dict.fromkeys(m for m, _ in rates):
        for family in FAMILIES:
            rows = [r[family] for (m, _), r in rates.items() if m == name]
            factor = 1 if family in ("R1", "R6") else 100
            print(name, family, *(f"{x:.3f}" for x in np.mean(rows, axis=0) * factor))
    print("\nMethod Seed Cases with no or all positive labels in R5, R7, R8")
    for (name, seed), data in rates.items():
        if seed:
            print(name, seed, *(round(x * 240) for f in ("R5", "R7", "R8") for x in data[f][5:7]))
    if (root / "style.csv").exists():
        styles = speaking(root / "style.csv")
        if styles.keys() != results.keys():
            raise ValueError("Unmatched speaking style and test runs")
        print("\nMethod Style accuracy with 95% CI, then direct, reserved, irritable, pleasing")
        by_case = {}
        for name in dict.fromkeys(m for m, _ in styles):
            recalls = np.mean([x for (m, _), x in styles.items() if m == name], axis=0)
            by_case[name] = recalls.mean(axis=1)
            print(name, np.round(interval(by_case[name], 4093) * 100, 3), np.round(recalls.mean(axis=0) * 100, 3))
        print(
            ours,
            "minus Vanilla, style points and 95% CI",
            np.round(interval(by_case[ours] - by_case["Vanilla"], 4093) * 100, 3),
        )
    if (root / "ablations.csv").exists():
        variants = calculate(root / "ablations.csv", 60)
        if len(variants) != 8:
            raise ValueError("Expected eight ablation rows")
        print("\nReward DA OR F Distinct/8 Copy")
        for (name, seed), scores in variants.items():
            if seed != 20261207:
                raise ValueError("Unmatched ablation seed")
            print(name, *np.round((scores.mean(axis=0) * scale)[[0, 7, 8, 9, 10]], 2))
        for (a, b), ci in component_intervals(variants).items():
            print(a, "minus", b, "points and 95% CI", np.round(100 * ci, 3))
    if (root / "wording.csv").exists():
        wording = reword(root / "wording.csv")
        if wording.keys() != results.keys():
            raise ValueError("Unmatched development and test runs")
        print("\nMethod Original Redraw Both Delta Same Para. 95% CI for Delta and for Para. minus Same")
        for name in dict.fromkeys(m for m, _ in wording):
            matrix = np.mean([x for (m, _), x in wording.items() if m == name], axis=0)
            print(
                name,
                *np.round(matrix.mean(axis=0) * 100, 2),
                np.round(interval(matrix[:, 3])[1:] * 100, 2),
                np.round(interval(matrix[:, 5] - matrix[:, 4])[1:] * 100, 2),
            )


if __name__ == "__main__":
    main()
