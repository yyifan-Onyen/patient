"""Build LaTeX rows directly from atomic v6 run summaries, with fixed column order."""

import argparse
from pathlib import Path
from statistics import mean

from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json, write_json
from patientrsi.evaluate import REFERENCES
from patientrsi.protocol import ROOT, SEEDS

from .acl_latex import render
from .acl_stats import aggregate, locate, paired

PAPER = Path(__file__).resolve().parents[1] / "docs/paper"
TABLES = PAPER / "tables"
PRIMARY = "J14-standard-sample"
SECONDARY = "J8-standard-sample"
OURS = "cross-4b/staged"  # run and method of our 4B policies: Vanilla GRPO first, identity in the last updates
NAMES = {
    "base": "4B base",
    "q8": "8B base",
    "psi": r"4B profile",
    "rules": "4B rules",
    "sft": "SFT",
    "dpo": "DPO",
    "vanilla": "Vanilla GRPO",
    "paired": r"\Paired{}",
    "anchor": r"\Paired{}",
    OURS: r"\Ours{}",
    "absolute": "Quality rating",
    "direct": "Direct target",
    "separate": "Separate groups",
    "no_veto": "No case check",
    "silent": "No null reward",
    "replace": "More contrasts",
}
COLS = ("DA", *FAMILIES, "OR", "F", "distinct", "copy")
BASELINES = (*REFERENCES, "sft", "dpo", "vanilla")
ABLATIONS = ("anchor", "paired", "absolute", "direct", "separate", "no_veto", "silent", "replace")


def read(split, name, protocol=PRIMARY, coverage="core"):
    root, policy = locate(name)
    return read_json(root / "summary" / split / protocol / coverage / (policy + ".json"))


def load_runs(split, method, protocol=PRIMARY, coverage="core", seeds=SEEDS):
    return [
        read(split, n, protocol, coverage)
        for n in ([method] if method in REFERENCES else [f"{method}-{s}" for s in seeds])
    ]


def fmt(value, key="DA", signed=False):
    mult = 1 if key == "distinct" else 100
    places = 2 if key == "distinct" else 1
    return format(value * mult, ("+" if signed else "") + f".{places}f")


def row(cells):
    return tuple(map(str, cells))


def number(stat, key, sd=False):
    v = fmt(stat[key]["mean"], key)
    if sd and stat[key]["sd"] is not None:
        v += r"_{\pm " + fmt(stat[key]["sd"], key) + "}"
    return v


def write(name, content):
    if isinstance(content, list):
        content = "\n".join(content)
    # Stored results call it by its place in the history of the interventions, the paper by what it rewards.
    content = content.replace("Intervention 3", "Identity reward").replace("intervention 3", "the identity reward")
    (TABLES / (name + ".tex")).write_text(content.strip() + "\n")


def table(name, cap, columns, header, body, star=False, space=3, size="footnotesize", pos="t"):
    write(name, render(name, cap, columns, header, body, star, space, size, pos))


def validation():
    results = [
        read_json(ROOT / "audit" / n)["stats"] for n in ("judge-heldout-evidence.json", "J14-standard-heldout.json")
    ]
    keys = ("facts", "concern", "hidden", "talk:change", "talk:against", "clarify", "correction", "fidelity:problem")
    names = (
        "R1 New fact",
        "R4 Concern",
        "R5 Disclosure",
        "R6 Change",
        "R6 Sustain/discord",
        "R7 Clarification",
        "R8 Correction",
        "Case error",
    )
    body = []
    for k, title in zip(keys, names, strict=True):
        vals = [f"{s[k]['precision']:.2f}/{s[k]['recall']:.2f}" for s in results]
        body.append(row([title, str(results[0][k]["positives"]), *vals]))
    table(
        "reader_accuracy",
        r"Precision/recall on 240 constructed replies (set B). $n_+$ counts positive decisions. Each R1 "
        r"item can contain multiple facts.",
        "lrcc",
        ["Reading", r"$n_+$", r"$\Jtrain$", r"$\Jtest$"],
        body,
        space=2,
    )
    write(
        "validation",
        r"""\input{tables/reader_accuracy}
The revised training prompt detects 53 of 72 known problems on A and flags 27 acceptable replies. On B, the
test judge achieves precision and recall of at least 0.90 for every directional reading
(Table~\ref{tab:reader_accuracy}). The fidelity question is harder. The test judge flags 48 of 72 errors
and 16 of 168 consistent replies. We treat F as a noisy diagnostic. The prevalence of known errors in these
probes is fixed by construction, so precision need not carry over to model outputs.""",
    )


def main_table(runs, name="main_results", label=r"Test results under $\Jtest$", capextra="", sd_only=False):
    header = [
        "Patient",
        r"DA$\uparrow$",
        "Facts",
        "Emotion",
        "Discl.",
        "Change",
        "Clarif.",
        "Corr.",
        "OR",
        "F",
        r"Distinct/8$\uparrow$",
        r"Copy$\downarrow$",
    ]
    rows = []
    for method, data in runs.items():
        stats = aggregate(data)
        if sd_only:
            if len(data) < 2:
                continue
            vals = [fmt(stats[k]["sd"], k) for k in COLS]
        else:
            vals = [number(stats, k, sd=(k == "DA")) for k in COLS]
        rows.append(row([NAMES[method], *vals]))
    if sd_only:
        header = [h.replace(r"$\uparrow$", "").replace(r"$\downarrow$", "") for h in header]
        cap = label + ". Units follow Table~" + r"\ref{tab:main_results}."
    else:
        cap = (
            label + r" on 240 patients. All values are percentages except Distinct/8. "
            r"8B base is an earlier sample from the untrained 8B patient than the one in Table~\ref{tab:main}, "
            r"which explains small differences. "
            + capextra
            + r" Shading marks the \hlfirst{best} and \hlsecond{second-best} values in each column."
        )
    table(
        name, cap, "l" + "r" * len(COLS), header, rows, star=True, space=2.1, size="small", pos="p" if sd_only else "t"
    )


def comparisons(runs, method):
    ours = runs[method]
    deltas = {}
    for other in ("vanilla", "dpo", "sft", "base"):
        target = runs[other] if other != "base" else runs[other] * len(ours)
        deltas[other] = paired([r["per_patient"] for r in ours], [r["per_patient"] for r in target])
    write_json(ROOT / "summary" / "paired-bootstrap.json", deltas)
    return deltas


def wording(runs):
    body = []
    for method, rs in runs.items():
        stats = aggregate(rs)
        body.append(row([NAMES[method], *[number(stats, k) for k in ("DA", "redraw", "rephrase", "OR_slot")]]))
    table(
        "wording",
        r"Matched wording test (\%). DA on the original lines, independent redraws, and paraphrases on "
        r"both sides. OR uses each line against its own paraphrase.",
        "lrrrr",
        ["Patient", "Orig.", "Redraw", "Both", "OR"],
        body,
        space=2.3,
    )


def pattern_counts(run, family):
    """Separate equal counts on two branches from the all-zero and all-one cases."""
    counts = run["errors"][family]
    forward, reverse, tie, zero, full = (counts.get(k, 0) for k in ("correct", "reversal", "tie", "never", "always"))
    cells = (forward, reverse, zero, full, tie - zero - full)
    if min(cells) < 0 or sum(cells) != len(run["per_patient"]):
        raise ValueError(f"Invalid patient partition for {family}")
    return cells


def behaviors(runs):
    body = []
    extra = []
    patterns = []
    for method, rs in runs.items():
        stats = aggregate(rs)
        cells = [NAMES[method]]
        counts = [NAMES[method]]
        for family in ["R5", "R7", "R8"]:
            cells.extend(
                [
                    number(stats, family + "_good"),
                    number(stats, family + "_bad"),
                    fmt(stats[family + "_diff"]["mean"], signed=True),
                ]
            )
            parts = [pattern_counts(r, family) for r in rs]
            total = sum(map(sum, parts))
            counts.extend(f"{100 * sum(c) / total:.1f}" for c in zip(*parts, strict=True))
        body.append(row(cells))
        patterns.append(row(counts))
        cells = [NAMES[method]]
        for family in ("R1", "R4", "R6"):
            for branch in ("good", "bad", "diff"):
                value = stats[f"{family}_{branch}"]["mean"]
                if family == "R4":
                    cells.append(fmt(value, signed=branch == "diff"))
                else:
                    cells.append(format(value, "+.2f" if branch == "diff" else ".2f"))
        extra.append(row(cells))
    table(
        "action_rates",
        r"Behavior by clinician line (\%). R5 disclosure after normalization or judgment, R7 "
        r"clarification after plain language or jargon, and R8 correction of accurate or mistaken "
        r"summaries. Each difference is the first rate minus the second in percentage points.",
        "lrrrrrrrrr",
        ["Patient", "Norm.", "Judge.", r"$\Delta$", "Plain", "Jargon", r"$\Delta$", "Acc.", "Error", r"$\Delta$"],
        body,
        star=True,
        space=4,
        pos="p",
    )
    table(
        "extra_rates",
        r"Test means by clinician line. R1 counts newly stated facts per reply. R4 gives the percentage "
        r"of replies expressing the concern. R6 averages the stance score from $-1$ to $+1$. "
        r"Each $\Delta$ subtracts the second mean from the first before rounding.",
        "lrrrrrrrrr",
        [
            "Patient",
            "Open",
            "Closed",
            r"$\Delta$",
            "Invite",
            "Redirect",
            r"$\Delta$",
            "Support",
            "Pressure",
            r"$\Delta$",
        ],
        extra,
        star=True,
        space=3,
        pos="p",
    )
    table(
        "patterns",
        r"Share of 240 test cases (\%), averaged over runs. Within a family the two counts out of eight "
        r"either differ in the expected direction (Exp.) or the reverse (Rev.), or agree. "
        r"Equal counts split into no positive labels (0), all positive (16) and one to seven on each side (Tie).",
        "l" + "r" * 15,
        ["Patient", *(["Exp.", "Rev.", "0", "16", "Tie"] * 3)],
        patterns,
        star=True,
        space=1.3,
        pos="p",
    )


def variants(runs):
    cols = ("DA", "OR", "F", "distinct", "copy")
    labels = NAMES | {"paired": "Initial rule", "anchor": "Revised rule"}
    body = [row([labels[m], *[number(aggregate(rs), k) for k in cols]]) for m, rs in runs.items()]
    table(
        "ablations",
        r"Development results after 125 updates and 32,000 online samples with the same seed. "
        r"Rows below the initial rule change one component of that rule. Dist. denotes Distinct/8.",
        "lrrrrr",
        ["Reward", r"DA$\uparrow$", r"OR$\downarrow$", r"F$\downarrow$", r"Dist.$\uparrow$", r"Copy$\downarrow$"],
        body,
        space=1.9,
    )


def subset(runs):
    keys = ("DA", "DA_screened", "OR", "OR_screened", "words")
    body = [
        row([NAMES[m], *[number(aggregate(rs), k) for k in keys[:-1]], f"{mean(r['words'] for r in rs):.1f}"])
        for m, rs in runs.items()
    ]
    table(
        "screen",
        r"Effects of excluding screen failures (subscript $s$) and mean response length in words on the full set.",
        "lrrrrr",
        ["Patient", "DA", r"DA$_s$", "OR", r"OR$_s$", "Words"],
        body,
        space=2.3,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--validation-only", action="store_true")
    p.add_argument("--phase", choices=["primary", "variants", "all"], default="all")
    p.add_argument("--method", default="paired")
    p.add_argument("--coverage", choices=["core", "full"], default="core")
    args = p.parse_args()
    if args.phase != "variants":
        validation()
    if args.validation_only:
        return
    if args.phase != "primary":
        variants({m: load_runs("dev", m, seeds=SEEDS[:1]) for m in ABLATIONS})
        if args.phase == "variants":
            return
    runs = {m: load_runs("test", m, coverage=args.coverage) for m in (*BASELINES, args.method)}
    main_table(
        runs,
        capextra=r"For trained models we report three-seed means with the sample SD in subscript for DA.",
    )
    main_table(runs, "sd", r"Sample standard deviations across three training runs", sd_only=True)
    behaviors(runs)
    subset(runs)
    if args.coverage == "full":
        wording(runs)
    print(comparisons(runs, args.method))


if __name__ == "__main__":
    main()
