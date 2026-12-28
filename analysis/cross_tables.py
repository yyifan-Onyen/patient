"""Write the main test table and the lineup ablation from the reports of ``analysis.cross``.

A policy or metric without a result prints a red dash. Nothing is estimated or carried over from another table.
Run ``analysis.cross --split test`` first, then this module. It also prints the decision rule of GOAL.md, section 4.
"""

import argparse
from pathlib import Path

from ocd_bench.store import read_json
from patientrsi.protocol import CONFIG, SEEDS

from .acl_stats import aggregate
from .acl_tables import write
from .cross import FOUR, OLD, OURS, load

REPORTS = Path(CONFIG["paths"]["runs"]) / FOUR
PENDING = r"\pending"
# Metric, heading and whether higher is better.
COLUMNS = [
    ("DA", r"DA$\uparrow$", True),
    ("joint", r"Joint$\uparrow$", True),
    ("manner", r"Manner$\uparrow$", True),
    ("case", r"Case$\uparrow$", True),
    ("copy", r"Copy$\downarrow$", False),
    ("F", r"F$\downarrow$", False),
    ("OR", r"OR$\downarrow$", False),
]
PROMPTS = [("base", "Standard prompt"), ("psi", "Profile prompt"), ("rules", "Rules prompt")]
BASELINES = [("sft", "SFT"), ("dpo", "DPO"), ("vanilla", "Vanilla GRPO")]
CONTROLS = [("vanilla_kl", "Vanilla GRPO + KL"), ("added", r"Average, $f(t+s)/2$")]
LAST = (OURS, r"\Ours{} (ours)")
GROUPS = {
    "4B": [*PROMPTS, None, *BASELINES, ("anchor", r"\Paired{}"), *CONTROLS, LAST],
    "8B": [*PROMPTS, None, *BASELINES, LAST],
}
ABLATIONS = [
    ("vanilla", "Vanilla GRPO"),
    None,
    (OURS, r"\Ours{}"),
    ("ranked_style", r"\quad Other manners only"),
    ("ranked_case", r"\quad Other cases only"),
    ("ranked_raw", r"\quad Raw posterior"),
    ("scaled", r"\quad $\varepsilon=1$"),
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
        r"\caption{Test results on 240 patients under $\Jtest$ (\%). DA and Joint are the primary measures. Guessing "
        r"is right 25\% of the time for manner and for case, so it earns at most 6.25\% on Joint. Trained rows average "
        r"over the seeds in the last column, with the sample SD of DA in subscript. The training reader is Qwen3-8B "
        r"for the 4B group and gpt-oss-20b for the 8B group, so rows are comparable only within a group."
        + notes([*body["4B"], *body["8B"]])
        + r"}\label{tab:main}",
        r"\centering\renewcommand{\arraystretch}{1.08}",
        r"\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}} & \textbf{Reacts?} & \textbf{Both?} & "
        r"\multicolumn{3}{c}{\textbf{Same patient?}} & "
        r"\multicolumn{2}{c}{\textbf{Errors}} & \multirow{2}{*}{\textbf{Seeds}} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
        " & " + " & ".join(names) + r" & \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{Qwen3-4B}} \\",
        *body["4B"],
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{Qwen3-8B}} \\",
        *body["8B"],
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def ablation_table(report):
    """Every row must come from the same single training seed."""
    if any(len(e["seeds"]) != 1 for e in report.values()):
        raise ValueError("Ablations compare one seed per row")
    columns = COLUMNS[:6]
    body = rows([r and (r[1], report.get(f"4B/{r[0]}"), False) for r in ABLATIONS], columns, seeds=False)
    body = [r"\midrule" if s.startswith(r"\addlinespace") else s for s in body]
    names = [name.replace("Manner", "Man.") for _, name, _ in columns]
    return [
        r"\begin{table}[t]",
        rf"\caption{{What the parts contribute. Qwen3-4B on 60 development cases, one training seed ({SEEDS[0]}) per "
        r"row (\%). Man.\ and Case denote recognition (chance 25\%)."
        + notes(body).replace(" of a group", "")
        + r"}\label{tab:cross_ablations}",
        r"\centering\renewcommand{\arraystretch}{1.0}",
        r"\footnotesize\setlength{\tabcolsep}{1.2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        rf"\multirow{{2}}{{*}}{{\textbf{{Reward}}}} & \multirow{{2}}{{*}}{{\textbf{{{names[0]}}}}} & "
        rf"\multirow{{2}}{{*}}{{\textbf{{{names[1]}}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Same patient?}}}} & "
        rf"\multirow{{2}}{{*}}{{\textbf{{{names[5]}}}}} \\",
        r"\cmidrule(lr){4-6}",
        " &  &  & " + " & ".join(names[2:5]) + r" & \\",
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


def difference(report, size, key, other="vanilla"):
    """Ours minus another method as (delta, interval). Paired over patients and shared seeds where available."""
    pair = report.get(f"{size}/ours-{other}", {}).get(key)
    if pair:
        return pair["delta"], pair["ci"]
    ours, base = (report.get(f"{size}/{m}", {}).get("stats", {}) for m in (OURS, other))
    if key not in ours or key not in base:
        return None
    return ours[key]["mean"] - base[key]["mean"], None


def criteria(report, size):
    """Decision rule of GOAL.md, section 4: name -> (delta, interval, met). None means that a result is missing."""
    rules = {
        "Joint above Vanilla": ("joint", "vanilla", lambda d, ci: ci is not None and ci[0] > 0),
        "DA within 2 points": ("DA", "vanilla", lambda d, ci: d >= -0.02),
        "F within 2 points": ("F", "vanilla", lambda d, ci: d <= 0.02),
        "Manner higher": ("manner", "vanilla", lambda d, ci: d > 0),
        "Case higher": ("case", "vanilla", lambda d, ci: d > 0),
        "Copy lower": ("copy", "vanilla", lambda d, ci: d < 0),
        "Best on DA too": ("DA", "vanilla", lambda d, ci: d >= 0),
    }
    if size == "4B":
        rules |= {
            "Joint above KL": ("joint", "vanilla_kl", lambda d, ci: d > 0),
            "Joint above average": ("joint", "added", lambda d, ci: d > 0),
        }
    out = {}
    for name, (key, other, met) in rules.items():
        found = difference(report, size, key, other)
        # Binary rounding must not decide a comparison at the tolerance itself.
        out[name] = found and (*found, met(round(found[0], 12), found[1]))
    return out


SUPPORT = (
    "Joint above Vanilla",
    "DA within 2 points",
    "F within 2 points",
    "Manner higher",
    "Case higher",
    "Copy lower",
)


def verdict(result):
    """The main claim needs every condition in SUPPORT. Being best on DA and novelty are separate claims."""
    if any(result[k] is None for k in SUPPORT):
        return "pending"
    return "supported" if all(result[k][2] for k in SUPPORT) else "NOT supported"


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
        result = criteria(report, size)
        print(size, "main claim:", verdict(result))
        for name, x in result.items():
            if x is None:
                print("  pending ", name)
                continue
            ci = "" if x[1] is None else " [{:+.2f}, {:+.2f}]".format(*(100 * v for v in x[1]))
            print("  met     " if x[2] else "  NOT met ", name, f"{100 * x[0]:+.2f}{ci}")


if __name__ == "__main__":
    main()
