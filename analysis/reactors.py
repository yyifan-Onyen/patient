"""Do patients still differ in how they react? Post hoc, on stored test replies and their Qwen3-14B labels.

Plan and rule: docs/experiment/2026-12-28_cross.md, 23:45. A cell is one behavior after one clinician line. In a cell a
patient has a share of replies that show the behavior. ``size`` is the spread of these shares between manners or between
patients without sampling noise, in points. ``share`` divides the same variance by p(1 - p), summed over cells, because
shares near 0 or 100 leave no room for a spread. ``odds`` is the spread between manners in log odds. It was added after
the first results, because equal effects in log odds would also lower ``share`` near 0 or 100. ``gap`` is the preset
contrast: how much more often a direct patient than a reserved one reveals the hidden thought when asked calmly.

    CUDA_VISIBLE_DEVICES="" $OCD_PY -m analysis.reactors
"""

from statistics import mean

import numpy as np

from ocd_bench.assign import STYLES
from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json, write_json
from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS, K

from .acl_tables import write
from .cross import EIGHT, FOUR, OLD, READER, RUNS
from .soup import READ

CELLS = [(f, s) for f in FAMILIES for s in "ab"]
GAP = CELLS.index(("R5", "a"))
POLICIES = {
    "4B": {m: [f"{OLD}/{m}-{s}" for s in SEEDS] for m in ("sft", "dpo", "vanilla")}
    | {m: [f"{READ[FOUR]}/{m}-{s}" for s in SEEDS] for m in ("balanced", "sum50_75")},
    "8B": {"sft": [f"{EIGHT}/sft-{SEEDS[0]}"], "dpo": [f"{EIGHT}/dpo-{SEEDS[0]}"]}
    | {"vanilla": [f"{EIGHT}/vanilla-{s}" for s in SEEDS]},
}
BASE = {"4B": f"{OLD}/base", "8B": f"{EIGHT}/base"}
MEASURES = ("manner size", "manner share", "patient size", "patient share", "manner odds", "gap")


def shares(run, split, patients):
    """Cells by patients: the share of a patient's replies that show the behavior."""
    folder, name = run.split("/")
    path = RUNS / folder / "evaluation" / split / name / "core" / READER
    out = np.full((len(CELLS), len(patients)), np.nan)
    for r in (r for f in sorted(path.glob("record-*.json")) for r in read_json(f)["result"]["records"]):
        for side in "ab":
            if (r["family"], side) in CELLS:
                shown = [m > 0 for m in r["m_" + side]]
                out[CELLS.index((r["family"], side)), patients.index(r["patient_id"])] = mean(shown)
    if np.isnan(out).any():
        raise ValueError(f"Incomplete: {run}")
    return out


def spread(x, groups, k=K):
    """The four measures. ``groups`` holds one manner index per patient. Every variance is free of sampling noise."""
    parts = [x[:, groups == g] for g in np.unique(groups)]
    centers = np.stack([p.mean(axis=1) for p in parts])
    noise = np.mean([p.var(axis=1, ddof=1) / p.shape[1] for p in parts], axis=0)
    manner = centers.var(axis=0, ddof=1) - noise
    patient = x.var(axis=1, ddof=1) - (x * (1 - x)).mean(axis=1) / (k - 1)
    p = centers.mean(axis=0)
    room = (p * (1 - p)).sum()
    out = []
    for v in (manner, patient):
        out += [100 * np.sign(v.mean()) * np.sqrt(abs(v.mean())), 100 * v.sum() / room]
    # A half reply is added on both sides, since a manner may show a behavior always or never.
    n = np.array([q.shape[1] * k for q in parts])[:, None]
    inner = (centers * n + 0.5) / (n + 1)
    odds = np.log(inner / (1 - inner))
    error = np.stack([q.var(axis=1, ddof=1) / q.shape[1] for q in parts]) / (inner * (1 - inner)) ** 2
    v = (odds.var(axis=0, ddof=1) - error.mean(axis=0)).mean()
    out.append(np.sign(v) * np.sqrt(abs(v)))
    direct, reserved = (x[GAP][groups == STYLES.index(m)].mean() for m in ("direct", "reserved"))
    out.append(100 * (direct - reserved))
    return np.array(out)


def jackknife(statistic, groups):
    """Value and 95% interval. Leaves out one patient at a time within its manner."""
    every = np.arange(len(groups))
    value, total = statistic(every), 0
    for g in np.unique(groups):
        own = every[groups == g]
        left = np.array([statistic(np.delete(every, i)) for i in own])
        total = total + (len(own) - 1) / len(own) * ((left - left.mean(axis=0)) ** 2).sum(axis=0)
    half = 1.96 * np.sqrt(total)
    return value, value - half, value + half


def compare(base, runs, groups):
    """Untrained, trained (mean over seeds) and their difference, for each measure."""
    before = lambda i: spread(base[:, i], groups[i])  # noqa: E731
    after = lambda i: np.mean([spread(x[:, i], groups[i]) for x in runs], axis=0)  # noqa: E731
    found = {
        "untrained": jackknife(before, groups),
        "trained": jackknife(after, groups),
        "difference": jackknife(lambda i: after(i) - before(i), groups),
    }
    return {m: {k: [round(float(v[j]), 2) for v in x] for k, x in found.items()} for j, m in enumerate(MEASURES)} | {
        "seeds": [[round(float(v), 2) for v in spread(x, groups)] for x in runs]
    }


def verdict(row):
    """The rule of 23:45 for one kind of group."""
    size, share = row
    if size["untrained"][1] <= 0:
        return "the untrained patients did not differ"
    if size["difference"][2] >= 0:
        return "no loss of the difference"
    return "interchangeable" if share["difference"][2] < 0 else "follows from the rates near 0 or 100"


def table(summary):
    """Spread between the manners before and after training, for each trained policy."""
    titles = {"sft": "SFT", "dpo": "DPO", "vanilla": "Vanilla GRPO"}
    titles |= {"balanced": "Intervention 3", "sum50_75": "Sum of two updates"}
    shown = (("manner size", 1), ("manner share", 1), ("manner odds", 2), ("gap", 1))

    def cell(v, digits):
        low, high = (f"{x:.{digits}f}".replace("-", r"\text{-}") for x in v[1:])
        return rf"${v[0]:.{digits}f}$ $[{low},{high}]$"

    lines = []
    for size, methods in POLICIES.items():
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{Qwen3-{size}}}}} \\"]
        first = summary[f"{size} vanilla"]
        lines.append("Untrained & " + " & ".join(cell(first[m]["untrained"], d) for m, d in shown) + r" \\")
        for m, runs in methods.items():
            row = summary[f"{size} {m}"]
            label = titles[m] + ("" if len(runs) > 1 else ", seed 1")
            lines.append(
                rf"{label} $-$ untrained & " + " & ".join(cell(row[k]["difference"], d) for k, d in shown) + r" \\"
            )
    return [
        r"\begin{table*}[t]",
        r"\caption{Do patients of different manners still react differently? 240 test cases. For each behavior and "
        r"clinician line we take the share of replies that show the behavior in each manner. Variation is its standard "
        r"deviation between the four manners in points, without sampling noise. Share divides the variance by $p(1-p)$ "
        r"(\%). Log odds is the variation in log odds, added after seeing the other columns. Direct $-$ reserved is "
        r"how much more often a direct patient reveals the hidden thought when asked calmly (points). Brackets hold "
        r"95\% intervals over patients (jackknife). Trained rows average the seeds.}",
        r"\label{tab:reactors}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & \textbf{Variation} & \textbf{Share} & \textbf{Log odds} & \textbf{Direct $-$ reserved} \\",
        *lines,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def main():
    cards, _ = design("test", "core")
    patients = sorted(cards)
    groups = np.array([STYLES.index(cards[p]["style"]) for p in patients])
    summary = {}
    for size, methods in POLICIES.items():
        base = shares(BASE[size], "test", patients)
        for method, runs in methods.items():
            loaded = [shares(r, "test", patients) for r in runs]
            row = compare(base, loaded, groups)
            row["verdict"] = {k: verdict([row[f"{k} size"], row[f"{k} share"]]) for k in ("manner", "patient")}
            trained = np.mean(loaded, axis=0)
            row["cells"] = {
                f + s: {
                    k: [round(100 * float(x[i, groups == g].mean()), 1) for g in range(len(STYLES))]
                    for k, x in (("untrained", base), ("trained", trained))
                }
                for i, (f, s) in enumerate(CELLS)
            }
            summary[f"{size} {method}"] = row
            print(f"\n{size} {method} ({len(runs)} seeds) {row['verdict']}")
            for m in MEASURES:
                print(f"  {m:14s}", *(f"{k} {v[0]:6.2f} [{v[1]:6.2f}, {v[2]:6.2f}]" for k, v in row[m].items()))
    write_json(RUNS / EIGHT / "reactors.json", summary)
    write("reactors", table(summary))
    for name in ("4B vanilla", "8B vanilla"):
        print(f"\n{name}: share showing the behavior, by {', '.join(STYLES)}")
        for cell, v in summary[name]["cells"].items():
            print(f"  {cell}  untrained {v['untrained']}  trained {v['trained']}")


if __name__ == "__main__":
    main()
