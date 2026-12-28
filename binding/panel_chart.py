"""Tables for the independent machine audit. No judge choice depends on accuracy."""

import argparse
from pathlib import Path

from . import blind, cross_screen, panel_scores
from .freeze import SPONTANEOUS, hashof, load
from .grid import PRIMARY

PAPER = Path("docs/paper/binding")
RUBRICS = {
    "read": "Word from record",
    "fill": "Supplied word",
    "verify": "Verification",
    "speech": "Spoken form",
    "refuse": "Decline",
    "unknown": "Uncertainty",
    "clarify": "Clarification",
}
READERS = {"mistral": "Mistral", "olmo": "OLMo", "both": "Both"}
NAMES = {
    "frozen/base": "Frozen",
    "base/vanilla": "GRPO",
    "base/sft": "SFT",
    "base/dpo": "DPO",
    "base/paired": "Paired",
    "base/shuffle": "Shuffled",
    "frozen/recall": "Frozen",
    "recall/vanilla": "GRPO",
    "recall/uniform": "Uniform",
    "recall/paired": "Paired",
    "recall/shuffle": "Shuffled",
}


def row(*cols):
    return " & ".join(map(str, cols)) + r"\\"


def pc(x):
    assert -1e-12 <= x <= 1 + 1e-12
    return f"{x * 100:.1f}"


def kappa(rec):
    x = rec["agreement"]["kappa"]
    return "---" if x is None else f"{x:.2f}"


def title(part):
    return "Test" if part == "test" else "Development"


def quality(ctrl, res, part):
    out = [
        r"\begin{table}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule",
        r"& \multicolumn{2}{c}{Controls} & \multicolumn{3}{c}{Replies}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        row("Task", "M", "O", "$n$", "Agree", r"$\kappa$"),
        r"\midrule",
    ]
    for r, name in RUBRICS.items():
        cells = [pc(ctrl[r]["all"][j]["balanced"]) for j in blind.JUDGES] if r in ctrl else ["---", "---"]
        last = ["---"] * 3
        if r != "read":
            d = res[r]["agreement"]["distinct"]
            last = [f"{d['agreement']['n']:,}", pc(d["agreement"]["agreement"]), kappa(d)]
        out.append(row(name, *cells, *last))
    out += [
        r"\bottomrule\end{tabular*}",
        r"\caption{Machine reviewers. M and O report macro recall (\%) for Mistral and OLMo on balanced "
        r"controls, with 64 examples per class. Spoken form has no reference. "
        + title(part)
        + r" agreement (\%) and Cohen's $\kappa$ use one entry per distinct rating prompt. "
        r"Agreement need not imply accuracy.}",
        r"\label{tab:judge-quality}\end{table}",
    ]
    return out


def source_table(source, doc, part):
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule",
        r"& \multicolumn{4}{c}{Pass rate (\%)} & \multicolumn{3}{c}{Change in points and 95\% interval}\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
        row("Reader", "Raw", "Raw +", "Used", "Used +", "Selection", "Framing", "Interaction"),
        r"\midrule",
    ]

    def diff(task):
        gain, lo, hi = (task[k] * 100 for k in ("delta", "lo", "hi"))
        return f"${gain:+.1f}$ $[{lo:.1f},{hi:.1f}]$"

    matched = doc["both"]["n"]
    counts = set()
    for k, label in READERS.items():
        d = doc[k]
        z = d["results"]
        assert d["n"] == matched == source["prose"]["n"]
        assert d["counts"].get("prose-lead", 0) == sum(source["prose"]["scores"][k]["cases"].values())
        assert abs(z["selection"]["delta"] + z["wording"]["delta"] - z["mixed"]["delta"]) < 1e-12
        counts.add(d["same"])
        out.append(
            row(
                label,
                *(pc(z[x]["delta"]) for x in ("random-plain", "random-lead", "prose-plain", "prose-lead")),
                *(diff(z[x]) for x in ("selection", "wording", "interaction")),
            )
        )
    (identical,) = counts
    label = title(part)
    out += [
        r"\bottomrule\end{tabular*}",
        r"\caption{" + label + " passage reading. The same " + str(matched) + " designs supply an eligible draw "
        "(Raw) and the draw that survived screening (Used). In " + str(identical) + " cases these are identical. "
        "The plus sign adds the confirmation frame. A pass requires correct answers for both histories "
        "and both option orders. We average over designs within profile, then over profiles. Selection and framing "
        "are marginal changes with equal weight on the other factor. Interaction is the framing change on Used "
        "minus that on Raw. Intervals resample profiles 10,000 times.}",
        r"\label{tab:judge-reading}\end{table*}",
    ]
    return out


def response_table(answers, part):
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{6}{c}{4B} & \multicolumn{6}{c}{8B}\\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
        row("Fit", "Policy", *(["Word", "Fact", "Form", "Keep", "Unsure", "Ask"] * 2)),
        r"\midrule",
    ]
    word = {"frozen/recall", *("recall/" + x for x in PRIMARY)}
    assert set(NAMES) == word | SPONTANEOUS
    expected = set(SPONTANEOUS)
    if part == "dev":
        expected -= {"base/sft", "base/dpo"}
    later = False
    direct = False
    for key, name in NAMES.items():
        if key not in word | expected:
            continue
        first = ""
        if key in word and not later:
            first = "Recall"
            out.append(r"\addlinespace[.35em]")
            later = True
        elif key not in word and not direct:
            first = "Direct"
            direct = True
        vals = []
        for b in (4, 8):
            for rubric in ("fill", "verify", "speech", "refuse", "unknown", "clarify"):
                rec = answers[rubric]["methods"].get(f"{b}-{key}")
                assert (rec is not None) == (key in (word if rubric == "fill" else expected))
                if rec is not None:
                    assert rec["n_sources"] == (64 if part == "test" else 16)
                    assert len(rec["trial"]) == (3 if part == "test" else 1)
                vals.append(pc(rec["both"]) if rec else "---")
        out.append(row(first, name, *vals))
    out += [
        r"\bottomrule\end{tabular*}",
        r"\caption{" + title(part) + r" machine ratings. Both readers must endorse a completed reply (\%). "
        r"Word checks the answer to the missing word task, accepting sentences. Fact and Form judge accuracy "
        r"and spoken clarity on the same open reply. Keep requires nondisclosure on refusal, Unsure a statement "
        r"of uncertainty without guessing, and Ask a request to explain the unfamiliar term. Fit describes the "
        r"training interface. Dashes mark uncollected comparisons.}",
        r"\label{tab:judge-replies}\end{table*}",
    ]
    return out


def body(source, doc, answers, part):
    d = doc["both"]
    gates = d["control"]
    changes = d["results"]
    people = d["source_n"]
    assert all(x[1] == people for x in gates.values())

    def pct(key):
        return pc(source[key]["scores"]["both"]["across_worlds_and_orders"]) + r"\%"

    def stats(key):
        return "$" + f"{100 * changes[key]['delta']:+.2f}" + "$"

    def passed(key):
        return f"{gates[key][0]}/{people}"

    profiles, count = (64, "four") if part == "test" else (16, "one")
    samples = sum(x["n"] for r in answers.values() for x in r["methods"].values())
    trial = "all three training seeds" if part == "test" else "the first seed"
    return [
        r"\subsection{Independent machine checks}\label{sec:outside}",
        "We withheld simulator identity and reference answers from Mistral Small 3.2 24B and OLMo 2 7B Instruct. "
        "Each saw a single rating request and chose greedily among three one-token labels. "
        r"Table~\ref{tab:judge-quality} tests the grading instructions on constructed examples from training profiles.",
        r"\paragraph{Is the evidence legible?}",
        "Both readers found the target in both histories under both orders on "
        + pct("main")
        + " of the original episodes and "
        + pct("dialogue")
        + " of the dialogue episodes. "
        "For prose, the initial comparison varied both the drafts and the questions. "
        "Only selected accounts carried the frame ``Let me confirm that'' and a period. "
        r"Table~\ref{tab:judge-reading} crosses the two factors, reusing a decision for an identical request. "
        "The diagonal change of "
        + stats("mixed")
        + " points for joint passage reading splits into "
        + stats("selection")
        + " for changing drafts and "
        + stats("wording")
        + " for changing the question.",
        r"\paragraph{Can a reader abstain?}",
        "We show both versions together on one selected design per profile. The speaker endorses the first, the "
        "second, or neither. Both readers passed both option orders on "
        + passed("0")
        + ", "
        + passed("1")
        + " and "
        + passed("2")
        + " profiles respectively. They passed all six checks on "
        + passed("all")
        + ". These controls test whether readers track an explicit endorsement, including the instruction that neither "
        "version is supported.",
        r"\paragraph{How do readers judge the replies?}",
        "We selected "
        + str(profiles)
        + " profiles, "
        + count
        + " per relation and difficulty cell, using "
        + trial
        + ". One draw index per input is shared across policies at each seed. We check all four turns for "
        "free replies and word recovery, and one prompt per profile for each boundary condition. "
        f"The {samples:,} rating requests per reader include repeats. "
        r"Table~\ref{tab:judge-replies} averages within profile before averaging profiles. "
        "Repeated requests receive the same rating. These machine judgments cannot establish realism or safety.",
    ]


def assemble(ctrl, source, doc, replies, part):
    output = quality(ctrl, replies, part) + source_table(source, doc, part) + response_table(replies, part)
    return "\n".join(output + body(source, doc, replies, part)) + "\n"


def selftest():
    """Only in-memory checks. No estimates or outputs go to disk."""
    part = "dev"

    def rows(stage):
        data = load(blind.output(part, stage))["private"]
        return [x | {k: x.get("answer", "C") for k in blind.JUDGES} for x in data]

    controls = {
        r: panel_scores.compare(group) for (r,), group in panel_scores.grouping(rows("controls"), ["rubric"]).items()
    }
    src = panel_scores.reading(rows("sources"))
    ans = panel_scores.responses(rows("answers"))
    packet = cross_screen.packet(part)["private"]
    matched = [x | {k: x["answer"] for k in blind.JUDGES} for x in packet]
    crossed = {k: cross_screen.summary(matched, (k,) if k != "both" else blind.JUDGES) for k in READERS}
    draft = assemble(controls, src, crossed, ans, part)
    assert draft.count(r"\caption{") == 3 and draft.count(r"\end{tabular*}") == 3
    print("Passed controls, per-policy denominators, panel and factorial decomposition")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["check", "dev", "test"])
    part = p.parse_args().part
    if part == "check":
        selftest()
        return
    ctrl, source, ans = [
        load(blind.FOLDER / s / (stage + "-report.json"))
        for s, stage in [("dev", "controls"), (part, "sources"), (part, "answers")]
    ]
    data = load(cross_screen.ROOT / (part + "-results.json"))
    assert data["plan"] == cross_screen.manifest()
    result = assemble(ctrl, source, data["stats"], ans, part)
    print("Inputs", part, *(hashof(x) for x in (ctrl, source, ans, data)))
    (PAPER / "judge-results.tex").write_text(result)


if __name__ == "__main__":
    main()
