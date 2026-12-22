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


def interval(case_means):
    draws = np.random.default_rng(21).integers(0, len(case_means), (10000, len(case_means)))
    return np.r_[case_means.mean(), np.quantile(case_means[draws].mean(axis=1), [0.025, 0.975])]


def resample(result, left, right):
    if sorted(s for m, s in result if m == left) != sorted(s for m, s in result if m == right):
        raise ValueError("Unmatched seeds")
    differences = [result[m, s][:, 0] - result[right, s][:, 0] for m, s in sorted(result) if m == left]
    return interval(np.mean(differences, axis=0))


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
    root = Path(__file__).parent
    if (root / "ablations.csv").exists():
        variants = calculate(root / "ablations.csv", 60)
        if len(variants) != 8:
            raise ValueError("Expected eight ablation rows")
        print("\nReward DA OR F Distinct/8 Copy")
        for (name, seed), scores in variants.items():
            if seed != 20261207:
                raise ValueError("Unmatched ablation seed")
            print(name, *np.round((scores.mean(axis=0) * scale)[[0, 7, 8, 9, 10]], 2))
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
