"""Package anonymized outcome readings. No text, prompts, paths, credentials, or private rating keys."""

import argparse
import csv
import shutil
from collections import defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ocd_bench.spec import direction
from ocd_bench.store import file_digest, read_json
from patientrsi.evaluate import design, freeze
from patientrsi.protocol import ROOT, SEEDS, K

from . import reproduce_acl as public
from .acl_latex import method_name
from .acl_stats import read_part
from .acl_style import CUES, STYLES, feature_blocks
from .acl_tables import ABLATIONS, NAMES, PAPER, PRIMARY, pattern_counts, read
from .rephrasing import match

PAIRED_LABEL = method_name(PAPER, "Paired")
LABELS = dict(
    base="4B", psi="Profile", rules="Rules", q8="8B", sft="SFT", dpo="DPO", vanilla="Vanilla", anchor=PAIRED_LABEL
)
VARIANT_LABELS = {m: NAMES[m] for m in ABLATIONS} | {"paired": "Initial rule", "anchor": "Revised rule"}
DOC = f"""# Numerical evidence for {PAIRED_LABEL}

Extract the ZIP and run reproduce.py with Python 3.11 and NumPy (tested with 2.3.5).
It recomputes the included tables and patient-paired intervals without loading a model.
All columns except Distinct/8 are multiplied by 100 in the main performance table.

## readings.csv

Each row is one paired comparison for a synthetic case. Case numbers join all 16 runs.
The four prompted references use 0 in the seed column. Fitted policies use their training seeds.
Each case has six contrasts and one independent paraphrase control (R0). The sign column
indicates the desired order. For R0 the sign is immaterial because OR uses the absolute deviation.
Columns a0 through a7 and b0 through b7 hold the 14B reader's behavioral values on each branch.
R1 counts new facts, R6 takes values -1, 0 and 1, and the other responses are binary.
An invalid reply has behavioral value zero.

For the branch tables, A and B are the two means and A-B uses the unrounded values.
R1 and R6 stay in their original units. All other branch means are percentages.
For R5, R7 and R8 the final five columns partition cases by positive counts on A and B.
Expected means more on A for disclosure and more on B for clarification or correction.
Reverse means the opposite, None means 0 of 16, All means 16 of 16 and MixedTie means
identical counts between one and seven per branch. These shares are percentages of cases
within each run, averaged over the fitted seeds.

Flags counts failures among two case checks per row, one per branch, including invalid or
unparsed audit replies. Distinct sums unique nonempty strings separately on each branch.
Copied counts draws with text found for at least three different cases in the same run.
These three counts were computed before removing all text. This bundle reproduces scoring
conditional on the recorded readings. It cannot independently validate the readers or recheck
string equality. The development threshold for OR is 0.12578125.

The paired intervals average the three within-seed differences for each case before resampling
240 cases with replacement 10,000 times. These intervals condition on the fitted policies.
"""

DEV_DOC = f"""
## ablations.csv

Same columns as readings.csv for the 60 development cases under a single training seed.
The exploratory DA intervals resample these 60 cases in pairs, 10,000 times.
Revised rule is the first run of {PAIRED_LABEL}. The six variants following Initial rule
change one component of the initial reward. Each row still gives two branches of eight.

## wording.csv

Each row contains three sets of paired readings for the same development case and family.
Columns a and b are the original answers, c and d are redraws at the same two lines, and e
and f are draws after rephrasing both lines. The suffix 0 through 7 indexes replies.
Paraphrase OR compares c with e and d with f. Same uses a with c and b with d.
The 95th percentile over the 720 comparisons between
the original and redrawn 4B samples (a with c and b with d) calibrates the shared threshold.
The development and test case numbers refer to disjoint sets of synthetic patients.

## style.csv

These are feature totals for eight replies at a time, with 24 development cases, 12 lines
per case and four alternative style instructions. Styles 1 to 4 denote direct, reserved,
irritable and pleasing speech. The first four features count whitespace tokens, distinct
tokens, characters and matches to [.?!]+ after lowercasing and replacing curly apostrophes.
Features v4 to v16 count non-overlapping Python regular expression matches in this order.

{chr(10).join(f"    v{i}  {cue}" for i, cue in enumerate(CUES, 4))}

The script divides totals by eight, centers across the four versions of each line and fits
scales and style centroids on the other 23 cases. All lines of the held-out case remain
together. Intervals resample the 24 case scores after averaging over training runs, with
10,000 draws and seed 4093. The classifier is fixed during resampling. No speech, private
case text or human scores are included.
"""


def records(split, name, items, ids, labels_by_method):
    rows = read_part(split, name, "core", PRIMARY)
    labels = defaultdict(set)
    for r in rows:
        for value in r["draws"]:
            if value.strip():
                labels[value.strip()].add(r["patient_id"])
    method, _, seed = name.partition("-")
    for item, r in zip(items, rows, strict=True):
        assert item["item_id"] == r["item_id"] and len(r["faithful"]) == 2
        distinct = sum(len({s.strip() for s in r["draws"][j : j + K]} - {""}) for j in (0, K))
        copied = sum(len(labels[t.strip()]) >= 3 for t in r["draws"])
        yield [
            labels_by_method[method],
            seed or 0,
            ids[r["patient_id"]],
            r["family"],
            direction(item["base_family"]),
            *map(int, r["m_a"] + r["m_b"]),
            2 - sum(r["faithful"]),
            distinct,
            copied,
        ]


def core(target, split, models, labels):
    cards, items = design(split, "core")
    ids = {p: i for i, p in enumerate(sorted(cards), 1)}
    with target.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        draws = [f"{s}{i}" for s in "ab" for i in range(K)]
        writer.writerow(["method", "seed", "case", "family", "sign", *draws, "flags", "distinct", "copied"])
        for name in models:
            writer.writerows(records(split, name, items, ids, labels))
    stats = public.calculate(target, len(ids))
    sides = public.branches(target, len(ids))
    for name in models:
        source = read(split, name)
        method, _, seed = name.partition("-")
        x = stats[labels[method], int(seed or 0)]
        cols = ("DA", *public.FAMILIES, "OR", "F", "distinct", "copy")
        assert np.allclose(x.mean(axis=0), [source[k] for k in cols], atol=1e-12, rtol=0)
        assert np.allclose(x[:, 0], [source["per_patient"][pid] for pid in sorted(ids)], atol=1e-12, rtol=0)
        for family, measured in sides[labels[method], int(seed or 0)].items():
            expected = [source[f"{family}_{key}"] for key in ("good", "bad", "diff")]
            if family in ("R5", "R7", "R8"):
                expected.extend(v / len(ids) for v in pattern_counts(source, family))
            np.testing.assert_allclose(measured, expected, atol=1e-12, rtol=0, err_msg=f"{name} {family}")
    print(len(stats), "verified policies", target.name)
    return stats


def wording(target, models):
    cards, items = design("dev", "core")
    groups = match(items + design("dev", "slots")[1])
    ids = {p: i for i, p in enumerate(sorted(cards), 1)}
    with target.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "seed", "case", "family", *(f"{s}{i}" for s in "abcdef" for i in range(K))])
        for name in models:
            method, _, seed = name.partition("-")
            rows = {r["item_id"]: r for part in ("core", "slots") for r in read_part("dev", name, part, PRIMARY)}
            for orig, left, right in groups:
                pair, a, b = (rows[item["item_id"]] for item in (orig, left, right))
                vals = pair["m_a"] + pair["m_b"] + a["m_a"] + b["m_a"] + a["m_b"] + b["m_b"]
                writer.writerow([LABELS[method], seed or 0, ids[orig["patient_id"]], orig["family"], *map(int, vals)])
    stats = public.reword(target)
    dev = read_json(ROOT / "summary/appendix.json")["wording"]
    for name in models:
        source = read("dev", name, coverage="full")
        method, _, seed = name.partition("-")
        x = stats[LABELS[method], int(seed or 0)]
        cols = ("DA", "redraw", "rephrase", "invariance_delta", "OR_slot")
        assert np.allclose(x[:, [0, 1, 2, 3, 5]].mean(axis=0), [source[k] for k in cols], atol=1e-12, rtol=0)
        idx = SEEDS.index(int(seed)) if seed else 0
        assert abs(x[:, 4].mean() - dev[method]["OR_same_by_seed"][idx]) < 1e-12
        assert np.allclose(x[:, 3], [source["delta_by_patient"][pid] for pid in sorted(ids)], atol=1e-12, rtol=0)
    print(len(stats), "verified policies", target.name)


def speaking(target, models):
    with target.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "seed", "case", "line", "style", *(f"v{i}" for i in range(17))])
        for name in models:
            method, _, seed = name.partition("-")
            totals = K * feature_blocks("dev", name)
            assert totals.shape == (24, 12, 4, 17) and np.array_equal(totals, totals.astype(int))
            for i, j, s in np.ndindex(totals.shape[:3]):
                writer.writerow([LABELS[method], seed or 0, i + 1, j + 1, s + 1, *totals[i, j, s].astype(int)])
    scores = public.speaking(target)
    summary = read_json(ROOT / "summary/appendix.json")["style"]
    by_case = {}
    for name in models:
        method, _, seed = name.partition("-")
        saved = read_json(ROOT / "summary/dev/style" / (name + ".json"))
        assert tuple(saved["styles"]) == STYLES
        observed = scores[LABELS[method], int(seed or 0)]
        np.testing.assert_allclose(observed.mean(axis=1), saved["per_case"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(observed.sum(axis=0) * 12, np.diag(saved["confusion"]), atol=1e-12, rtol=0)
    for m in LABELS:
        means = np.mean([x for (label, _), x in scores.items() if label == LABELS[m]], axis=0)
        by_case[m] = means.mean(axis=1)
        calculated = public.interval(by_case[m], 4093)
        np.testing.assert_allclose(calculated, [summary[m]["mean"], *summary[m]["ci"]], atol=1e-12, rtol=0)
    gap = summary["anchor"]["difference_vs_vanilla"]
    actual = public.interval(by_case["anchor"] - by_case["vanilla"], 4093)
    np.testing.assert_allclose(actual, [gap["mean"], *gap["ci"]], atol=1e-12, rtol=0)
    print(len(scores), "verified policies", target.name)


def build(pilot=False, full=False):
    models = list(freeze("anchor")["models"])
    folder = ROOT / ("evidence-check" if pilot else "evidence")
    folder.mkdir(exist_ok=True)
    target = folder / "readings.csv"
    files = ["README.md", "reproduce.py", target.name]
    if full:
        variants = [f"{m}-{SEEDS[0]}" for m in (ABLATIONS[:2] if pilot else ABLATIONS)]
        ablations = core(folder / "ablations.csv", "dev", variants, VARIANT_LABELS)
        if not pilot:
            labels = {v: k for k, v in VARIANT_LABELS.items()}
            comparisons = read_json(ROOT / "summary/ablation-checks.json")["paired"]
            derived = public.component_intervals(ablations)
            assert len(derived) == len(comparisons)
            for (a, b), interval in derived.items():
                stored = comparisons[f"{labels[a]}-{labels[b]}"]
                assert np.allclose(interval, [stored["delta"], *stored["ci"]], atol=1e-12, rtol=0)
        wording(folder / "wording.csv", models)
        speaking(folder / "style.csv", models)
        files.extend(["ablations.csv", "wording.csv", "style.csv"])
    if pilot:
        models = [m for m in models if m == "base" or m == f"sft-{SEEDS[0]}"]
    stats = core(target, "test", models, LABELS)
    if pilot:
        return
    intervals = read_json(ROOT / "summary/paired-bootstrap.json")
    for m in ("vanilla", "dpo"):
        x = public.resample(stats, PAIRED_LABEL, LABELS[m])
        assert np.allclose(x, [intervals[m]["delta"], *intervals[m]["ci"]], atol=1e-12, rtol=0)
    (folder / "README.md").write_text(DOC + (DEV_DOC if full else ""))
    shutil.copyfile(public.__file__, folder / "reproduce.py")
    (manuscript,) = PAPER.glob("*.tex")
    result = ROOT / f"{manuscript.stem}-evidence.zip"
    with ZipFile(result, "w", ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(folder / name, name)
    with ZipFile(result) as archive:
        assert archive.testzip() is None and archive.namelist() == files
    print(result.name, file_digest(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--full", action="store_true", help="Also reproduce both development tables after all ablations finish"
    )
    args = p.parse_args()
    build(args.pilot, args.full)
