"""Write the main test table and the development ablations from the stored summaries and trait readings.

A policy or metric without a result prints a red dash. Nothing is estimated or carried over from another table.
Also prints the rule of GOAL.md, section 4, against the mean of all Vanilla seeds and against the seeds of our runs.
"""

import argparse
from statistics import mean, stdev

from ocd_bench.store import read_json
from patientrsi.protocol import SEEDS

from .acl_manner import add_accuracy
from .acl_stats import aggregate
from .acl_tables import OURS, write
from .cross import EIGHT, FOUR, OLD, RUNS, against_all, collect, load
from .remind import NOTED
from .soup import HEARD, READ, TETHERED

METHOD = OURS.split("/")[1]
PENDING = r"\pending"
# Metric, heading and whether higher is better. Copy mostly follows reply length and gets no rank.
COLUMNS = [
    ("DA", r"DA$\uparrow$", True),
    ("accuracy", r"Classifier$\uparrow$", True),
    ("manner", r"Manner$\uparrow$", True),
    ("case", r"Case$\uparrow$", True),
    ("joint", r"Joint$\uparrow$", True),
    ("copy", r"Copy$\downarrow$", None),
    ("F", r"F$\downarrow$", False),
    ("OR", r"OR$\downarrow$", False),
]
PROMPTS = [("base", "Untrained"), ("psi", "Profile prompt"), ("rules", "Rules prompt")]
BASELINES = [("sft", "SFT"), ("dpo", "DPO"), ("vanilla", "Vanilla GRPO")]
# Shown in the main table once they have test results, and always among the ablations.
CONTROLS = [("vanilla_kl", "Vanilla GRPO + KL"), ("added", r"Direct sum, $f(t+s)/2$")]
LAST = (METHOD, r"\Ours{} (ours)")
GROUPS = {
    "4B": [*PROMPTS, None, *BASELINES, ("anchor", r"\Paired{}"), LAST],
    "8B": [*PROMPTS, None, *BASELINES, LAST],
}
# The same policy with its manner repeated before the reply (analysis.remind), shown under the row it extends. The four
# policies of a size were sealed together, so a size gets both rows or none.
REPEATED = {"base": ("remindzero", SEEDS[:1]), "vanilla": ("remind", SEEDS)}
FOLDERS = {"4B": NOTED[FOUR], "8B": NOTED[EIGHT]}
# Vanilla GRPO with the KL penalty that kept the voice on development cases (analysis.tether), or with the listener
# penalty of the strength chosen there (analysis.listen). Each is tested once.
PENALTIES = [("kl05", "+ KL penalty", TETHERED)]
PENALTIES += [(k, "+ listener penalty", HEARD) for k in ("listen03", "listen1", "listen3")]
# Policies between reaction and voice, sealed together (analysis.soup). They close each group.
BETWEEN = [("balanced", "Identity reward"), ("sum50_75", "Sum of two updates")]
# At 8B, their replies hold stage directions and notes, so the table reads the spoken words alone (analysis.spoken).
ALOUD = {"8B": f"{EIGHT}-spoken"}
SPOKEN = r"\rlap{$^\ddagger$}"
# Rows of the development table. The names of runs that have not been started are placeholders.
ABLATIONS = [
    ("vanilla", "Vanilla GRPO"),
    None,
    (METHOD, r"\Ours{}"),
    ("staged_open", r"\quad No gate"),
    ("staged_style", r"\quad Manners only"),
    ("staged_case", r"\quad Cases only"),
    ("staged_raw", r"\quad Raw posterior"),
    None,
    ("vanilla_branch", "Vanilla, continued"),
    ("vanilla_kl", "Vanilla + KL"),
    ("added", r"Sum, $f(t+s)/2$"),
]
TRAINED = {"sft": "SFT", "dpo": "DPO"}
ONE = r"1\rlap{$^\dagger$}"


def shown(entry, key):
    """Mean in percent as printed, or None if the report lacks it."""
    stat = (entry or {}).get("stats", {}).get(key)
    return None if stat is None else f"{100 * stat['mean']:.1f}"


def ranks(values, higher):
    """Best and second-best printed values. An incomplete column has no ranks."""
    if higher is None or None in values or len(values) < 2:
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
            n = len(entry["seeds"]) if entry else 0
            cells.append("n/a" if prompted else ONE if n == 1 else str(n) if n else PENDING)
        lines.append(" & ".join(cells) + r" \\")
        i += 1
    return lines


def notes(lines):
    """Caption sentences that depend on what the table holds."""
    text = "\n".join(lines)
    out = ""
    if r"\hlfirst" in text:
        out += r" Shading marks the \hlfirst{best} and \hlsecond{second-best} values of each group, except for Copy, "
        out += "which follows reply length."
    if ONE in text:
        out += r" $\dagger$ marks a single seed."
    if SPOKEN in text:
        out += (
            r" $\ddagger$ reads the spoken words alone, without stage directions and notes (Appendix~\ref{app:stage})."
        )
    if PENDING in text:
        out += rf" {PENDING}{{}} marks readings we do not have."
    return out


def framed(default, negative):
    """Both versions of a table behind the switch of the manuscript, or one if they agree."""
    return default if default == negative else [r"\ifnegative", *negative, r"\else", *default, r"\fi"]


def main_table(report, tested_only=False):
    """The negative framing keeps only rows that have test results and names the baselines that are missing."""
    missing = [label for m, label in TRAINED.items() if f"8B/{m}" not in report]
    verb = "was" if len(missing) == 1 else "were"
    unfinished = f" {' and '.join(missing)} {verb} not finished for Qwen3-8B." if missing and tested_only else ""
    prompted = {m for m, _ in PROMPTS}
    body = {}
    for size, methods in GROUPS.items():
        tested = [c for c in CONTROLS if f"{size}/{c[0]}" in report]
        shown_rows = [*methods[:-1], *tested, methods[-1]]
        if tested_only:
            shown_rows = [r for r in shown_rows if r is None or f"{size}/{r[0]}" in report]
        entries = []
        for r in shown_rows:
            entries.append(r and (r"\quad " + r[1], report.get(f"{size}/{r[0]}"), r[0] in prompted))
            extra = r and r[0] in REPEATED and report.get(f"{size}/{REPEATED[r[0]][0]}")
            if extra:
                entries.append((r"\quad\quad + repeated manner", extra, r[0] in prompted))
            if r and r[0] == "vanilla":
                entries += [
                    (r"\quad\quad " + label, report[f"{size}/{m}"], False)
                    for m, label, _ in PENALTIES
                    if f"{size}/{m}" in report
                ]
        entries += [
            (r"\quad " + label + SPOKEN * (size in ALOUD), report[f"{size}/{m}"], False)
            for m, label in BETWEEN
            if f"{size}/{m}" in report
        ]
        body[size] = rows(entries, COLUMNS)
    names = [name for _, name, _ in COLUMNS]
    return [
        r"\begin{table*}[t]",
        r"\caption{Test results on 240 patients under $\Jtest$ (\%). DA and Joint are the primary measures. "
        r"Classifier is the accuracy of a text classifier for the manner, which reaches 33\% from the clinician line "
        r"alone (Table~\ref{tab:classifier}). Guessing earns 25\% on Classifier, Manner and Case. The first rows of a "
        r"group are untrained and differ in the prompt. Repeated manner adds the manner right before the reply. "
        r"Trained rows average the seeds in the last column (subscript: sample SD of DA). Rows are comparable "
        r"only within a group, since the training readers differ."
        + unfinished
        + notes([*body["4B"], *body["8B"]])
        + r"}\label{tab:main}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}} & \textbf{Reacts?} & "
        r"\multicolumn{3}{c}{\textbf{Same patient?}} & \textbf{Both?} & \textbf{Reuse} & "
        r"\multicolumn{2}{c}{\textbf{Errors}} & \multirow{2}{*}{\textbf{Seeds}} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9}",
        " & " + " & ".join(names) + r" & \\",
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\textit{Qwen3-4B}} \\",
        *body["4B"],
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\textit{Qwen3-8B}} \\",
        *body["8B"],
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def ablation_table(report):
    """Every row must come from the same single training seed."""
    if any(len(e["seeds"]) != 1 for e in report.values()):
        raise ValueError("Ablations compare one seed per row")
    wanted = ("DA", "joint", "manner", "case", "copy", "F")
    columns = sorted((c for c in COLUMNS if c[0] in wanted), key=lambda c: wanted.index(c[0]))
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
        r"\footnotesize\setlength{\tabcolsep}{1.1pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        rf"\multirow{{2}}{{*}}{{\textbf{{Method}}}} & \multirow{{2}}{{*}}{{\textbf{{{names[0]}}}}} & "
        rf"\multirow{{2}}{{*}}{{\textbf{{{names[1]}}}}} & \multicolumn{{2}}{{c}}{{\textbf{{Same patient?}}}} & "
        rf"\multirow{{2}}{{*}}{{\textbf{{{names[4]}}}}} & "
        rf"\multirow{{2}}{{*}}{{\textbf{{{names[5]}}}}} \\",
        r"\cmidrule(lr){4-5}",
        " &  &  & " + " & ".join(names[2:4]) + r" & & \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def first_seed(split="dev"):
    """Reports of the first training seed only."""
    out = {}
    for method, _ in filter(None, ABLATIONS):
        name = f"{method}-{SEEDS[0]}"
        found = load(OLD if method == "vanilla" else FOUR, name, split)
        if found:
            out[f"4B/{method}"] = dict(seeds=[name], stats=aggregate([found]))
    return out


def compared(table, size, other, runs):
    """Ours against a set of runs: patient-paired differences where the module has them, and plain ones for errors."""
    ours = table.get((size, METHOD), {})
    if not ours or not runs:
        return None
    pair = against_all({(size, METHOD): ours, (size, other): runs}, size, METHOD, other)
    a, b = (aggregate(list(x.values())) for x in (ours, runs))
    return pair | {k: dict(delta=a[k]["mean"] - b[k]["mean"], ci=None) for k in ("F", "copy") if k in a and k in b}


def build(table):
    """Means per method, then ours against all Vanilla seeds, against the seeds our runs share, and the controls."""
    report = {
        f"{size}/{m}": dict(seeds=list(runs), stats=aggregate(list(runs.values()))) for (size, m), runs in table.items()
    }
    for size in GROUPS:
        vanilla = table.get((size, "vanilla"), {})
        seeds = {n[-8:] for n in table.get((size, METHOD), {})}
        sets = {
            "vanilla": ("vanilla", vanilla),
            "vanilla-own": ("vanilla", {n: x for n, x in vanilla.items() if n[-8:] in seeds}),
            **{m: (m, table.get((size, m), {})) for m, _ in CONTROLS},
        }
        for name, (other, runs) in sets.items():
            if found := compared(table, size, other, runs):
                report[f"{size}/ours-{name}"] = found
    return report


BASES = ("vanilla", "vanilla-own")


def criteria(report, size):
    """Rule of GOAL.md, section 4: name -> (delta, interval, met) of the less favorable baseline, None if missing."""
    rules = {
        "Joint above Vanilla": ("joint", BASES, lambda d, ci: ci[0] > 0),
        "DA within 2 points": ("DA", BASES, lambda d, ci: d >= -0.02),
        "F within 2 points": ("F", BASES, lambda d, ci: d <= 0.02),
        "Manner higher": ("manner", BASES, lambda d, ci: d > 0),
        "Case higher": ("case", BASES, lambda d, ci: d > 0),
        "Copy lower": ("copy", BASES, lambda d, ci: d < 0),
        "Best on DA too": ("DA", BASES, lambda d, ci: d >= 0),
    }
    if size == "4B":
        rules |= {
            "Joint above KL": ("joint", ("vanilla_kl",), lambda d, ci: d > 0),
            "Joint above sum": ("joint", ("added",), lambda d, ci: d > 0),
        }
    out = {}
    for name, (key, bases, met) in rules.items():
        found = [report.get(f"{size}/ours-{b}", {}).get(key) for b in bases]
        if None in found:
            out[name] = None
            continue
        # Lower is better for errors and copies, so the largest difference is the least favorable one there.
        worst = (max if key in ("F", "copy") else min)(found, key=lambda x: x["delta"])
        # Binary rounding must not decide a comparison at the tolerance itself.
        out[name] = worst["delta"], worst["ci"], all(met(round(x["delta"], 12), x["ci"]) for x in found)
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


def sealed(size, run, methods, aloud=None):
    """Report entries of policies that share a lock of their own, or nothing until all of them are read.

    ``aloud`` names the run that reads only the spoken words of the replies sampled in ``run``.
    """
    out = {}
    for method, seeds in methods:
        names = [f"{method}-{s}" for s in seeds]
        found = [load(aloud or run, n, "test") for n in names]
        files = [RUNS / run / "classifier" / f"test-{run}-{n}-all.json" for n in names]
        if aloud:
            files = [RUNS / f"cross-{size.lower()}" / "stage" / f"test-{run}-{n}.json" for n in names]
        if not all(x and "joint" in x for x in found) or not all(f.exists() for f in files):
            return {}
        values = [read_json(f)["mean"] / 100 for f in files]
        stats = aggregate(found)
        stats["accuracy"] = dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)
        out[f"{size}/{method}"] = dict(seeds=names, stats=stats)
    return out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = build(collect("test"))
    # The 12-21 run already evaluated the untrained 8B patient with the same prompt, cases and reader.
    if "8B/base" not in report and (old := load(OLD, "q8", "test")):
        report["8B/base"] = dict(seeds=["q8"], stats=aggregate([old]))
    add_accuracy(report, GROUPS)
    for size in GROUPS:
        report |= sealed(size, FOLDERS[size], REPEATED.values())
        report |= sealed(size, READ[f"cross-{size.lower()}"], [(m, SEEDS) for m, _ in BETWEEN], ALOUD.get(size))
        for method, _, folder in PENALTIES:
            report |= sealed(size, folder[f"cross-{size.lower()}"], [(method, SEEDS)])
    write("main", framed(main_table(report), main_table(report, tested_only=True)))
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
