"""Write the main test table and the lineup ablation from the reports of ``analysis.cross``.

A policy or metric without a result prints a red dash. Nothing is estimated or carried over from another table.
Run ``analysis.cross --split test`` first, then this module. It also prints the five criteria fixed before the results.
"""

import argparse
from pathlib import Path

from ocd_bench.store import read_json
from patientrsi.protocol import CONFIG, SEEDS

from .acl_stats import aggregate
from .acl_tables import write
from .cross import FOUR, OLD, load

REPORTS = Path(CONFIG["paths"]["runs"]) / FOUR
PENDING = r"\pending"
# Metric, heading and whether higher is better.
COLUMNS = [
    ("DA", r"DA$\uparrow$", True),
    ("manner", r"Manner$\uparrow$", True),
    ("case", r"Case$\uparrow$", True),
    ("copy", r"Copy$\downarrow$", False),
    ("F", r"F$\downarrow$", False),
    ("OR", r"OR$\downarrow$", False),
]
PROMPTS = [("base", "Standard prompt"), ("psi", "Profile prompt"), ("rules", "Rules prompt")]
BASELINES = [("sft", "SFT"), ("dpo", "DPO"), ("vanilla", "Vanilla GRPO")]
OURS = [("cross", r"\Ours{} (ours)")]
GROUPS = {
    "4B": [*PROMPTS, None, *BASELINES, ("anchor", r"\Paired{}"), *OURS],
    "8B": [*PROMPTS, None, *BASELINES, *OURS],
}
ABLATIONS = [
    ("vanilla", "Vanilla GRPO"),
    ("vanilla_kl", r"\quad + KL penalty"),
    None,
    ("cross", r"\Ours{}"),
    ("cross_style", r"\quad Other manners only"),
    ("cross_case", r"\quad Other cases only"),
    ("cross_add", r"\quad Average, $f(t+s)/2$"),
]


def shown(entry, key):
    """Mean in percent as printed, or None if the report lacks it."""
    stat = (entry or {}).get("stats", {}).get(key)
    return None if stat is None else f"{100 * stat['mean']:.1f}"


def ranks(values, higher):
    """Best and second-best printed values. An incomplete column has no ranks."""
    if None in values:
        return {}
    best = sorted(set(map(float, values)), reverse=higher)[:2]
    return {i: ("hlfirst", "hlsecond")[best.index(float(v))] for i, v in enumerate(values) if float(v) in best}


def rows(entries, columns, seeds=True):
    """LaTeX rows for (label, report entry or None, prompted) triples. A None row adds a small gap."""
    real = [e for e in entries if e]
    marks = {key: ranks([shown(entry, key) for _, entry, _ in real], up) for key, _, up in columns}
    lines, i = [], 0
    for row in entries:
        if row is None:
            lines.append(r"\addlinespace[2pt]")
            continue
        label, entry, prompted = row
        cells = [label]
        for key, _, _ in columns:
            value = shown(entry, key)
            if value is None:
                cells.append(PENDING)
                continue
            sd = entry["stats"][key].get("sd")
            if key == "DA" and sd is not None:
                value += rf"_{{\pm {100 * sd:.1f}}}"
            cell = f"${value}$"
            cells.append(rf"\{marks[key][i]}{{{cell}}}" if i in marks[key] else cell)
        if seeds:
            cells.append("n/a" if prompted else str(len(entry["seeds"])) if entry else PENDING)
        lines.append(" & ".join(cells) + r" \\")
        i += 1
    return lines


def notes(lines):
    """Caption sentences that depend on what the table holds."""
    text = "\n".join(lines)
    out = ""
    if r"\hlfirst" in text:
        out += r" Shading marks the \hlfirst{best} and \hlsecond{second-best} values of a group in complete columns"
        out += ", whatever the number of seeds." if any(s.endswith(r"& 1 \\") for s in lines) else "."
    if PENDING in text:
        out += rf" {PENDING}{{}} marks results that do not exist yet."
    return out


def main_table(report):
    prompted = {m for m, _ in PROMPTS}
    body = {
        size: rows([r and (r"\quad " + r[1], report.get(f"{size}/{r[0]}"), r[0] in prompted) for r in methods], COLUMNS)
        for size, methods in GROUPS.items()
    }
    names = [name for _, name, _ in COLUMNS]
    return [
        r"\begin{table*}[t]",
        r"\caption{Test results on 240 patients under $\Jtest$ (\%). Manner and case recognition are four-way choices "
        r"(chance 25\%). For trained models we report the mean over the seeds in the last column, with the sample SD "
        r"in subscript for DA where there are several. The training reader is Qwen3-8B for the 4B group and "
        r"gpt-oss-20b for the 8B group, so rows are comparable only within a group."
        + notes([*body["4B"], *body["8B"]])
        + r"}\label{tab:main}",
        r"\centering\renewcommand{\arraystretch}{1.08}",
        r"\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}} & \textbf{Reacts?} & \multicolumn{3}{c}{\textbf{Same patient?}} & "
        r"\multicolumn{2}{c}{\textbf{Errors}} & \multirow{2}{*}{\textbf{Seeds}} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        " & " + " & ".join(names) + r" & \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Qwen3-4B}} \\",
        *body["4B"],
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Qwen3-8B}} \\",
        *body["8B"],
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def ablation_table(report):
    """Every row must come from the same single training seed."""
    if any(len(e["seeds"]) != 1 for e in report.values()):
        raise ValueError("Ablations compare one seed per row")
    columns = COLUMNS[:5]
    body = rows([r and (r[1], report.get(f"4B/{r[0]}"), False) for r in ABLATIONS], columns, seeds=False)
    body = [r"\midrule" if s.startswith(r"\addlinespace") else s for s in body]
    names = [name.replace("Manner", "Man.") for _, name, _ in columns]
    return [
        r"\begin{table}[t]",
        rf"\caption{{What the lineup contributes. Qwen3-4B on 60 development cases, one training seed ({SEEDS[0]}) per "
        r"row (\%). Man.\ and Case denote recognition (chance 25\%)."
        + notes(body).replace(" of a group", "")
        + r"}\label{tab:cross_ablations}",
        r"\centering\renewcommand{\arraystretch}{1.0}",
        r"\footnotesize\setlength{\tabcolsep}{1.9pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        rf"\multirow{{2}}{{*}}{{\textbf{{Reward}}}} & \multirow{{2}}{{*}}{{\textbf{{{names[0]}}}}} & "
        rf"\multicolumn{{3}}{{c}}{{\textbf{{Same patient?}}}} & \multirow{{2}}{{*}}{{\textbf{{{names[4]}}}}} \\",
        r"\cmidrule(lr){3-5}",
        " &  & " + " & ".join(names[1:4]) + r" & \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def first_seed(split="dev"):
    """Reports of the first training seed only. ``table-dev.json`` averages over every seed a method has."""
    out = {}
    for method, _ in filter(None, ABLATIONS):
        name = f"{method}-{SEEDS[0]}"
        found = load(OLD if method == "vanilla" else FOUR, name, split)
        if found:
            out[f"4B/{method}"] = dict(seeds=[name], stats=aggregate([found]))
    return out


def criteria(report, size):
    """The five conditions of GOAL.md against Vanilla GRPO. None means that a result is missing."""
    ours, other = (report.get(f"{size}/{m}", {}).get("stats", {}) for m in ("cross", "vanilla"))
    tests = dict(
        DA=lambda d: d >= -0.02,
        manner=lambda d: d > 0,
        case=lambda d: d > 0,
        copy=lambda d: d < 0,
        F=lambda d: d <= 0.02,
    )
    out = {}
    for key, met in tests.items():
        if key not in ours or key not in other:
            out[key] = None
            continue
        # The patient-paired difference uses the seeds that both methods have.
        pair = report.get(f"{size}/cross-vanilla", {}).get(key)
        delta = pair["delta"] if pair else ours[key]["mean"] - other[key]["mean"]
        out[key] = dict(delta=delta, ci=pair and pair["ci"], met=met(round(delta, 12)))
    return out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    path = REPORTS / "table-test.json"
    report = read_json(path) if path.exists() else {}
    # The 12-21 run already evaluated the untrained 8B patient with the same prompt, cases and reader.
    if "8B/base" not in report and (old := load(OLD, "q8", "test")):
        report["8B/base"] = dict(seeds=["q8"], stats=aggregate([old]))
    write("main", main_table(report))
    write("cross_ablations", ablation_table(first_seed()))
    for size in GROUPS:
        for key, x in criteria(report, size).items():
            if x is None:
                print(size, key, "pending")
                continue
            ci = "" if x["ci"] is None else " [{:+.2f}, {:+.2f}]".format(*(100 * v for v in x["ci"]))
            print(size, key, f"{100 * x['delta']:+.2f}{ci}", "met" if x["met"] else "NOT met")


if __name__ == "__main__":
    main()
