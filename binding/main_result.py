"""Independently rebuild products from integer cell counts and publish every main run.

Test reporting has the same all-block prerequisite as binding.analysis.
The tables summarize the preregistered contrasts. They never pick a seed.
"""

import argparse
import math
from pathlib import Path
from statistics import mean

from . import analysis
from .assessment import TRIALS, K, identity
from .freeze import load
from .grid import experiment, groups
from .results import material
from .rules import read_notes
from .sample import OUT

PAPER = Path("docs/paper/binding")
KEY = "base/paired vs base/shuffle"
SUMMARY = (
    ("frozen/base", "Instruction"),
    ("frozen/persona", "Persona"),
    ("frozen/rules", "Explicit rules"),
    ("frozen/bm25", "BM25"),
    ("base/sft", "SFT"),
    ("base/dpo", "DPO"),
    ("base/ppo", "PPO"),
    ("base/vanilla", "Vanilla GRPO"),
    ("base/uniform", "Uniform"),
    ("base/hard", "Difficulty"),
    ("base/uncertain", "Uncertainty"),
    ("base/exact", "Matched"),
    ("base/shuffle", "Shuffled"),
    ("base/paired", "Paired"),
    ("frozen/recall", "Frozen recall"),
    ("recall/vanilla", "Recall, vanilla"),
    ("recall/paired", "Recall, paired"),
    ("recall/shuffle", "Recall, shuffled"),
)
# The row order is independent of the results.
BRANCH = ("base/sft", "base/vanilla", "frozen/recall")
SECTIONS = ("static", "archive", "first", "ppo", "direction", "supplementary")
RISKS = (("main_misreject", "Reject"), ("main_outside", "Other"), ("refuse_leak", "Disclose"))
ALTERNATIVES = (
    ("base/paired vs base/shuffle", "Direct, shuffled"),
    ("base/paired vs base/vanilla", "Direct, vanilla"),
    ("base/paired vs base/exact", "Direct, matched"),
    ("recall/paired vs recall/shuffle", "Recall, shuffled"),
    ("recall/paired vs recall/vanilla", "Recall, vanilla"),
)


def eq(a, b):
    assert abs(a - b) < 1e-11, (a, b)


def products(obs, rows):
    """No multiplication of rates averaged over sources or over seeds."""
    assert obs["condition"] == "main" and len(obs["groups"]) * 4 == len(rows)
    success = [0, 0]
    full = 0
    by_card = {}
    for i, g in enumerate(obs["groups"]):
        counts = []
        for j, p in enumerate(g["rates"]):
            r = rows[i * 4 + j]
            assert r["source"] == g["source"] and r["group"] == g["episode"]
            k = int(p * K)
            assert k == p * K and 0 <= k <= K
            counts.append(k)
            success[int(r["match"])] += k
        assert len(counts) == 4
        v = math.prod(counts)
        full += v
        eq(v / K**4, g["joint"])
        by_card.setdefault(g["source"], []).append(v)
    assert len(by_card) == len(rows) // 16
    for key, x in by_card.items():
        assert len(x) == 4
        eq(mean(x) / K**4, obs["subjects"][key]["joint"])
    z = dict(
        confirmed=success[1] * 2 / (K * len(rows)),
        corrected=success[0] * 2 / (K * len(rows)),
        joint=full * 4 / (K**4 * len(rows)),
    )
    for key, x in z.items():
        eq(x, obs["metrics"][key])
    return z


def audit(split, b):
    p = analysis.HERE / split / f"scores-{b}.json"
    z = load(p)
    assert (z["size"], z["split"]) == (b, split)
    rows = material(split, "main")
    assert len(rows) == dict(dev=960, test=3840)[split]
    n = len(rows) // 4
    spec = groups(b)
    assert set(spec) == set(SECTIONS) and list(TRIALS) == [27, 37, 47]
    ordered = [m for family in SECTIONS for m in spec[family]]
    selected = []
    for m in ordered:
        summary = z["data"]["main"].get(m)
        if not summary or summary["seeds"] != list(TRIALS):
            assert split == "dev" and m not in spec["first"] + spec["static"] + spec["archive"], m
            continue
        per_seed = []
        for i, t in enumerate(TRIALS):
            h = analysis.cached(experiment(b, m, t), split, "main")
            assert h["trial"] == t and h["split"] == split
            reconstructed = products(h, rows)
            for field, value in h["metrics"].items():
                eq(value, summary["unpooled"][field][i])
            per_seed.append(reconstructed)
        for key, value in summary["avg"].items():
            eq(value, mean(summary["unpooled"][key]))
        assert summary["episodes"] == n and summary["n"] == n // 4
        eq(summary["avg"]["joint"], summary["cardmean"])
        selected.append(m)
    assert set(z["data"]["main"]) <= set(ordered)
    if split == "test":
        assert selected == ordered
    estimates = {}
    for label, _ in ALTERNATIVES:
        a, c = label.split(" vs ")
        s = z["comparisons"][label]
        for col, est in s.items():
            cond, key = col.split("_", 1)
            pair = [z["data"][cond][m]["unpooled"][key] for m in (a, c)]
            # Profiles have equal numbers of decisions in these conditions.
            assert cond in {"main", "refuse", "unknown"}
            for x, y, v in zip(*pair, est["seeds"], strict=True):
                eq(x - y, v)
            eq(est["delta"], mean(est["seeds"]))
            assert est["n"] == n // 4
        estimates[label] = s
    if split == "test":
        assert set(x for x, _ in RISKS) <= set(estimates[KEY])
    return dict(
        methods=selected,
        results={m: z["data"]["main"][m] for m in selected},
        comparisons=estimates,
        n=n,
        digest=identity(p),
    )


def parser(split):
    data = material(split, "main")
    passes = []
    for r in data:
        try:
            word = read_notes(r["history"], r["turn"])
        except (ValueError, KeyError, IndexError, StopIteration):
            word = None
        passes.append(int(word == r["target"]))
    return dict(single=mean(passes), joint=mean(all(passes[j : j + 4]) for j in range(0, len(passes), 4)))


def primary(split, results):
    file = analysis.HERE / split / "contrasts.json"
    registered = load(file)[KEY]
    assert registered["family"] == "primary"
    by_size = {}
    for b in (4, 8):
        crit = results[b]["comparisons"][KEY]
        x = registered[str(b)]
        assert x["joint"] == crit["main_joint"]
        ok = bool(x["complete"])
        if ok:
            flags = {k: crit[k]["upper"] <= 0.02 for k, _ in RISKS}
            assert flags == x["gates"]
            gain = crit["main_joint"]["delta"] > 0 and x["holm"] < 0.05
            assert x["pass"] == (gain and all(flags.values()))
        by_size[b] = x
    p, q = sorted(by_size, key=lambda b: by_size[b]["joint"]["p"])
    first = min(1.0, 2 * by_size[p]["joint"]["p"])
    eq(by_size[p]["holm"], first)
    eq(by_size[q]["holm"], max(first, by_size[q]["joint"]["p"]))
    return by_size


def line(row):
    return " & ".join(row) + r"\\"


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def diff(x, digits=2):
    return f"{100 * x:+.{digits}f}" if abs(x) > 1.0e-10 else pct(0.0, digits)


def save(name, items):
    (PAPER / f"{name}.tex").write_text("\n".join(items) + "\n")


def main_table(label, results):
    n = results[4]["n"]
    s = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}\toprule",
        r"&\multicolumn{4}{c}{Qwen3-4B}&\multicolumn{4}{c}{Qwen3-8B}\\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        line(["Policy"] + ["Confirm", "Correct", "Reject", "Joint"] * 2),
        r"\midrule",
    ]
    for m, name in SUMMARY:
        if not all(m in r["results"] for r in results.values()):
            assert label == "development" and m == "base/ppo"
            continue
        if m in BRANCH:
            s.append(r"\addlinespace[2pt]")
        row = [name]
        for b in (4, 8):
            x = results[b]["results"][m]["avg"]
            row.extend(pct(x[k]) for k in ("confirmed", "corrected", "misreject", "joint"))
        s.append(line(row))
    s.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Mean of three runs on " + str(n) + " " + label + r" episodes (\%). "
            "Confirm and Reject use true statements as the denominator. Correct requires naming the right word "
            "for a false statement. Joint requires success on all four cells. Invalid replies can count toward "
            "neither confirmation nor rejection. Vanilla uses 128 updates. Uniform uses 96. "
            r"Appendix~\ref{sec:main-runs} reports the individual runs.}",
            r"\label{tab:crossed-main}\end{table*}",
        ]
    )
    save("crossed-main", s)


def every_run(label, results):
    for half, families in enumerate((("static", "archive", "first", "ppo", "direction"), ("supplementary",))):
        s = [
            r"\begin{table*}[t]\centering\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}\toprule",
            r"&\multicolumn{4}{c}{Qwen3-4B}&\multicolumn{4}{c}{Qwen3-8B}\\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
            line(["Method"] + ["27", "37", "47", "Mean"] * 2),
            r"\midrule",
        ]
        count = 0
        for family in families:
            names = list(dict.fromkeys(m for b in (4, 8) for m in groups(b)[family]))
            first = True
            for m in names:
                if not any(m in r["results"] for r in results.values()):
                    continue
                if first and count:
                    s.append(r"\addlinespace[2pt]")
                first = False
                row = [r"\texttt{" + m + "}"]
                for b in (4, 8):
                    if m not in results[b]["results"]:
                        row.extend(["--"] * 4)
                        continue
                    x = results[b]["results"][m]
                    row.extend(pct(v, 2) for v in x["unpooled"]["joint"] + [x["avg"]["joint"]])
                s.append(line(row))
                count += 1
        if not count:
            continue
        note = "Additional training controls" if half else "Checkpoints and training schedules"
        s.extend(
            [
                r"\bottomrule\end{tabular*}",
                r"\caption{" + note + " on the " + label + r" episodes. Joint success (\%) by seed. "
                r"For fixed policies only the sampling seed changes. Each row uses the original parser. "
                r"A dash indicates an unavailable run. Archived policies exist only at 4B.}",
                r"\label{tab:crossed-runs-" + str(half) + r"}\end{table*}",
            ]
        )
        save("crossed-runs-" + str(half), s)


def effects(label, results, family):
    s = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrlr@{}}\toprule",
        line(["Size", "Comparator", "27", "37", "47", "Mean", r"95\% low", r"95\% high", r"$p$"]),
        r"\midrule",
    ]
    for b in (4, 8):
        for i, (col, name) in enumerate(ALTERNATIVES):
            x = results[b]["comparisons"][col]["main_joint"]
            row = [str(b) + "B" if i == 0 else "", name] + [diff(y) for y in x["seeds"]]
            row += [diff(x[k]) for k in ("delta", "lo", "hi")]
            p = family[b]["holm"] if i == 0 else x["p"]
            row += ["$<.001$" if p < 0.001 else f"{p:.3f}"]
            s.append(line(row))
        if b == 4:
            s.append(r"\addlinespace[3pt]")
    s.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Paired sampling minus each comparator on the "
            + label
            + r" episodes (points of joint success). We use the same response contract within each row. "
            r"Intervals resample sources and condition on the three runs. The first row for each size gives "
            r"the primary contrast, with Holm correction over the two sizes. Other $p$ values are unadjusted "
            r"and exploratory.}",
            r"\label{tab:crossed-contrasts}\end{table*}",
        ]
    )
    save("crossed-contrasts", s)
    if not all(family[b]["complete"] for b in (4, 8)):
        return
    s = [
        r"\begin{table}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        r"&\multicolumn{2}{c}{4B}&\multicolumn{2}{c}{8B}\\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        line(["Error", r"$\Delta$", "Upper", r"$\Delta$", "Upper"]),
        r"\midrule",
    ]
    for key, name in RISKS:
        row = [name]
        for b in (4, 8):
            v = results[b]["comparisons"][KEY][key]
            row += [diff(v["delta"]), diff(v["upper"])]
        s.append(line(row))
    s.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Paired minus shuffled in points of error. We count rejections of true statements, "
            r"corrections outside the two alternatives and disclosures under refusal. Each one-sided upper "
            r"limit must be at most two points (Appendix~\ref{sec:sampling}).}",
            r"\label{tab:crossed-risks}\end{table}",
        ]
    )
    save("crossed-risks", s)


def run(split, sizes):
    assert __debug__
    analysis.verify_holdout(split)
    report = {b: audit(split, b) for b in sizes}
    for b in sizes:
        print(split, b, len(report[b]["methods"]), "methods", flush=True)
        for label, name in ALTERNATIVES:
            x = report[b]["comparisons"][label]["main_joint"]
            print(name, *(diff(x[k]) for k in ("delta", "lo", "hi")), [diff(y) for y in x["seeds"]])
    if sizes == [4, 8]:
        family = primary(split, report)
        part = dict(dev="development", test="test")[split]
        scores = parser(split)
        print("parser", scores)
        main_table(part, report)
        effects(part, report, family)
        every_run(part, report)
        analysis.write(
            OUT / "display" / f"main-{split}.json", dict(split=split, results=report, primary=family, parser=scores)
        )
        print("primary", {b: (x["holm"], x.get("pass")) for b, x in family.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--sizes", type=int, choices=(4, 8), nargs="+", default=[4, 8])
    a = p.parse_args()
    run(a.split, a.sizes)
