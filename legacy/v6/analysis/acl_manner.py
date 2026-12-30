"""Tables on whether the four manners of speaking can still be told apart.

``classifier.tex`` and the main table read the results that ``analysis.classifier`` stored for each policy.
``voices.tex`` gives recognition and mutual information for both readers on the test cases, and ``voices_dev.tex``
compares the interventions with their references on the development cases. Both read the manner that a reader picked
for every audited reply (``analysis.voices``). ``cut.tex`` compares replies
cut to the same length. A missing reading stays marked as pending.

    $OCD_PY -m analysis.acl_manner
"""

import argparse
import inspect
from statistics import mean, stdev

import numpy as np
import torch

from ocd_bench.store import cached, digest, read_json
from patientrsi.protocol import SEEDS
from patientrsi.traits import folder

from . import classifier
from .acl_stats import paired
from .acl_tables import write
from .acl_voices import counts, information, summarize
from .cross import EIGHT, FOUR, OLD, RUNS
from .cut import BANDS

PENDING = r"\pending"
SINGLE = ("base", "psi", "rules")
POLICIES = (
    ("base", "Untrained"),
    ("psi", "Profile prompt"),
    ("rules", "Rules prompt"),
    ("sft", "SFT"),
    ("dpo", "DPO"),
    ("vanilla", "Vanilla GRPO"),
    ("anchor", r"\Paired{}"),
)
# Run of the policies and run whose folder holds the classifier results.
SIZES = {"4B": (OLD, FOUR), "8B": (EIGHT, EIGHT)}
FIRST = "8"
READINGS = (("J14", "plain"), ("O20", "plain"), ("J14", "reworded"))
VANILLA = [f"{OLD}/vanilla-{s}" for s in SEEDS]
EARLY, LAST = [f"{FOUR}/balanced-{SEEDS[0]}@50"], [f"{FOUR}/staged-{s}" for s in SEEDS[:2]]


def names(method):
    return [method] if method in SINGLE else [f"{method}-{s}" for s in SEEDS]


def accuracy(size, method, words="all", source=""):
    """Stored classifier results per policy name: share of held-out replies given the right manner.

    ``source`` names the policy whose replies trained the classifier, if not the policy itself.
    """
    run, home = SIZES[size]
    trained = f"-from-{run}-{source}" if source else ""
    files = {n: RUNS / home / "classifier" / f"test-{run}-{n}-{words}{trained}.json" for n in names(method)}
    return {n: read_json(f) for n, f in files.items() if f.exists()}


def add_accuracy(report, methods):
    """Put the classifier into the report of the main table. It may exist before the other readings do."""
    for size, rows in methods.items():
        for method, _ in filter(None, rows):
            found = accuracy(size, method)
            if not found:
                continue
            entry = report.setdefault(f"{size}/{method}", dict(seeds=list(found), stats={}))
            if len(found) != len(entry["seeds"]):
                raise ValueError(f"Classifier and readings cover different seeds: {size}/{method}")
            values = [x["mean"] / 100 for x in found.values()]
            entry["stats"]["accuracy"] = dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)
    return report


INPUTS = (
    ("patient_history", "Patient's earlier turns"),
    ("clinician_history", "Clinician's earlier turns"),
    ("clinician_line", "Clinician's line"),
    ("concern", "Text of the worry"),
    ("background", "Life background and facts"),
)
SPLITS = 8


def everywhere(rows, style):
    """Accuracy per patient, averaged over several assignments of patients to folds. One split of 240 texts is noisy."""
    docs = [classifier.tokens(r["text"]) for r in rows]
    label = np.array([classifier.ORDER.index(style[r["patient"]]) for r in rows])
    hit = {}
    for seed in range(SPLITS):
        fold = classifier.folds(style, seed)
        group = np.array([fold[r["patient"]] for r in rows])
        for f in range(classifier.FOLDS):
            inside, outside = np.flatnonzero(group != f), np.flatnonzero(group == f)
            guess = classifier.predict([docs[i] for i in inside], label[inside], [docs[i] for i in outside])
            for i, g in zip(outside, guess, strict=True):
                hit.setdefault(rows[i]["patient"], []).append(g == label[i])
    return {p: float(np.mean(v)) for p, v in hit.items()}


def given():
    """The classifier on what the patient is told, without the description of its manner."""
    torch.set_num_threads(4)
    parts, style = classifier.inputs("test")
    cards = {p: c for p, c in classifier.design("test", "core")[0].items() if p in style}
    parts["concern"] = [dict(patient=p, text=c["concern"]["text"]) for p, c in cards.items()]
    parts["background"] = [
        dict(patient=p, text=" ".join([c["profile"]["life"], c["profile"]["onset"], *(f["text"] for f in c["facts"])]))
        for p, c in cards.items()
    ]
    # These texts never change, so the slow part runs once for each version of them and of the classifier.
    steps = (
        classifier.tokens,
        classifier.folds,
        classifier.matrix,
        classifier.predict,
        classifier.interval,
        everywhere,
    )
    inputs = [{k: parts[k] for k, _ in INPUTS}, style, SPLITS, classifier.FOLDS, [inspect.getsource(f) for f in steps]]
    path = RUNS / FOUR / "classifier" / f"given-{digest(inputs)[:12]}.json"
    return cached(
        path, inputs, lambda: {k: classifier.interval(list(everywhere(parts[k], style).values())) for k, _ in INPUTS}
    )


def classifier_table(told, read=accuracy):
    out, spread = [], [0]

    def add(label, method, whole, first):
        cells = []
        for found in (whole, first):
            spread.extend(d for x in found.values() for d in (x["mean"] - x["ci"][0], x["ci"][1] - x["mean"]))
            cells += [*(f"${found[n]['mean']:.1f}$" if n in found else "" for n in names(method)), "", ""][:3]
        return " & ".join([rf"\quad {label}", *cells]) + r" \\"

    def head(text):
        return [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{text}}}}} \\"]

    for size in SIZES:
        both = [(m, label, read(size, m), read(size, m, FIRST)) for m, label in POLICIES]
        if body := [add(label, m, a, b) for m, label, a, b in both if a]:
            out += [*head(f"Qwen3-{size}, trained on its own replies"), *body]
    for size in SIZES:
        both = [(m, label, read(size, m, "all", "base"), read(size, m, FIRST, "base")) for m, label in POLICIES[1:]]
        if body := [add(label, m, a, b) for m, label, a, b in both if a]:
            out += [*head(f"Qwen3-{size}, trained on replies of the untrained patient"), *body]
    out += head("What the patient is given")
    for key, label in INPUTS:
        x = told[key]
        print(label, f"{x['mean']:.1f} [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]")
        out.append(
            rf"\quad {label} & \multicolumn{{6}}{{l}}{{${x['mean']:.1f}$ $[{x['ci'][0]:.1f},{x['ci'][1]:.1f}]$}} \\"
        )
    return [
        r"\begin{table}[t]",
        r"\caption{Can a simple classifier tell the four manners apart? Accuracy (\%, chance 25\%) of a logistic "
        r"regression on words and word pairs, tested on held-out patients. Columns 1 to "
        r"3 are training seeds. Each value covers 26{,}880 replies to 240 test patients. The 95\% intervals over "
        rf"patients reach at most {max(spread):.1f} points to either side. The last block "
        r"classifies the inputs instead, without the description of the manner, averaged over "
        r"eight splits.}\label{tab:classifier}",
        r"\centering\scriptsize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Whole reply}} & \multicolumn{3}{c}{\textbf{First eight words}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"\textbf{Method} & 1 & 2 & 3 & 1 & 2 & 3 \\",
        *out,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def pooled(policies, split, reader, wording):
    """Replies per patient and picked manner, summed over the policies, or None while one is missing."""
    found = [counts(p, split, reader, wording) for p in policies]
    if None in found:
        return None
    return sum(t for t, _ in found), found[0][1]


def eight(read=lambda name: counts(name, "test", "J14", "plain")):
    """The Vanilla runs at 8B whose test replies have been read, in the order of their seeds."""
    return [name for s in SEEDS if read(name := f"{EIGHT}/vanilla-{s}")]


def voices_table():
    rows = []
    for size, base, vanilla in (("4B", f"{OLD}/base", VANILLA), ("8B", f"{EIGHT}/base", eight())):
        listed = [("Untrained", [base])]
        if len(vanilla) > 1:
            listed += [("Vanilla GRPO", vanilla), *((rf"\quad seed {i}", [n]) for i, n in enumerate(vanilla, 1))]
        else:
            listed += [("Vanilla GRPO, seed 1", vanilla)]
        if size == "4B":
            listed += [("DPO, seed 1", [f"{OLD}/dpo-{SEEDS[0]}"])]
        rows += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Qwen3-{size}}}}} \\"]
        for label, policies in listed:
            cells = []
            for reader, wording in READINGS:
                got = pooled(policies, "test", reader, wording)
                if not got:
                    cells += [PENDING] * 2
                    continue
                s = summarize(*got)
                (a, b), (c, d) = s["recognized_ci"], s["information_ci"]
                cells += [f"${s['recognized']:.1f}$ $[{a:.1f},{b:.1f}]$"]
                # An estimate corrected for bias can fall just below zero.
                # One matrix over several seeds would hide what each of them still tells apart.
                one = f"${s['information']:.3f}$" + (f" $[{max(c, 0):.3f},{d:.3f}]$" if wording == "plain" else "")
                cells += [one if len(policies) == 1 else "by seed"]
                print(f"test {size} {label:22} {reader} {wording:8}", *cells[-2:])
            rows.append(" & ".join([label, *cells]) + r" \\")
    return [
        r"\begin{table*}[t]",
        r"\caption{Which manner does a reader hear? Share of replies whose assigned manner is picked (\%, chance 25\%) "
        r"and mutual information between assigned and picked manner (bits, at most 2, corrected for small samples), on "
        r"240 test cases. Brackets hold 95\% intervals over patients. Reworded describes the manners without "
        r"the words of the patient prompt. Shares weight the four manners equally, which can shift them by 0.1 from "
        r"Table~\ref{tab:main}." + late(rows) + r"}\label{tab:voices}",
        r"\centering\scriptsize\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Qwen3-14B}} & \multicolumn{2}{c}{\textbf{gpt-oss-20b}} & "
        r"\multicolumn{2}{c}{\textbf{Qwen3-14B, reworded}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r" & Recognized & Information & Recognized & Information & Recognized & Information \\",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def late(rows):
    return r" \pending{} marks readings we do not have." if any(PENDING in r for r in rows) else ""


def recognition(policies, split, reader, wording, without=None):
    """Share of recognized replies per patient, averaged over the policies. ``without`` drops one manner."""
    got = pooled(policies, split, reader, wording)
    if not got:
        return None
    table, style = got
    keep = np.flatnonzero(style != without) if without is not None else np.arange(len(style))
    return {int(i): float(table[i, style[i]] / table[i].sum()) for i in keep}


def voices_dev_table():
    base, dpo, pleasing = [f"{OLD}/base"], [f"{OLD}/dpo-{SEEDS[0]}"], 3
    comparisons = (
        (r"3 at 50 $-$ untrained", EARLY, base),
        (r"3 at 50 $-$ DPO, seed 1", EARLY, dpo),
        (r"7, seed 1 $-$ untrained", LAST[:1], base),
        (r"7, seed 2 $-$ untrained", LAST[1:], base),
        (r"7 $-$ Vanilla GRPO", LAST, VANILLA),
    )
    rows = []
    for name, start in (*((n, base) for n in VANILLA), *((n, [f"{EIGHT}/base"]) for n in eight())):
        for reader in ("J14", "O20"):
            for without in (None, pleasing):
                a, b = (recognition(p, "test", reader, "plain", without) for p in ([name], start))
                if a and b:
                    x = paired([a], [b])
                    low, high = x["ci"]
                    title = "all" if without is None else "without pleasing"
                    print(f"test {name} {reader} {title}: {100 * x['delta']:+.1f} [{100 * low:.1f}, {100 * high:.1f}]")
    for label, ours, reference in comparisons:
        for title, without in ((label, None), (r"\quad without pleasing", pleasing)):
            cells = []
            for reading in READINGS:
                a, b = (recognition(p, "dev", *reading, without) for p in (ours, reference))
                if not a or not b:
                    cells.append(PENDING)
                    continue
                r = paired([a], [b])
                low, high = r["ci"]
                cells.append(f"${100 * r['delta']:+.1f}$ $[{100 * low:.1f},{100 * high:.1f}]$")
            print(f"dev {title:28}", *cells)
            rows.append(" & ".join([title, *cells]) + r" \\")
    return [
        r"\begin{table*}[t]",
        r"\caption{Manner recognition of \version{}s 3 (update 50) and 7 against their references on 60 development "
        r"cases, in percentage points with 95\% intervals over patients. Every second row leaves out the 16 patients "
        r"with the pleasing manner." + late(rows) + r"}\label{tab:voices_dev}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}",
        r"\toprule",
        r" & Qwen3-14B & gpt-oss-20b & Qwen3-14B, reworded \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def cut_rows(answers, rounds=10_000):
    """Untrained and trained score with the difference, for the manner and the case, in cells.

    Every pair counts once. Patients are drawn with all their pairs, since a subset holds more pairs of some patients.
    """
    ids = sorted({r["patient"] for r in answers})
    where = {p: i for i, p in enumerate(ids)}
    pick = np.random.default_rng(21).integers(len(ids), size=(rounds, len(ids)))
    out = []
    for key in ("manner", "case"):
        hits, pairs = np.zeros((2, len(ids))), np.zeros(len(ids))
        for r in answers:
            trained = int(r["policy"] == "trained")
            hits[trained, where[r["patient"]]] += r[key]
            pairs[where[r["patient"]]] += trained
        old, new = 100 * hits.sum(1) / pairs.sum()
        draws = 100 * (hits[1] - hits[0])[pick].sum(1) / pairs[pick].sum(1)
        low, high = np.quantile(draws, [0.025, 0.975])
        out += [f"${old:.1f}$", f"${new:.1f}$", f"${new - old:+.1f}$ $[{low:.1f},{high:.1f}]$"]
    return out


def whole(full):
    """Uncut readings of both replies, on the lines where the trained reply is not shorter than the untrained one."""
    sides = {}
    for policy, name in (("reference", f"{OLD}/base"), ("trained", full)):
        run, name = name.split("/")
        place = folder(run, "test", name)
        case = {(r["item"], r["side"]): r["case"] for r in read_json(place / "traits-J14.json")["result"]}
        sides[policy] = {
            (r["item"], r["side"]): r
            | dict(policy=policy, manner=r["heard"] == r["style"], case=case[r["item"], r["side"]])
            for r in read_json(place / "voices-J14-plain.json")["result"]
        }
    old, new = sides["reference"], sides["trained"]
    return [side[k] for k in old if new[k]["words"] >= old[k]["words"] for side in (old, new)]


def heard_information(answers):
    """Information of the picks on each side, in bits."""
    out = []
    for policy in ("reference", "trained"):
        m = np.zeros((len(classifier.ORDER),) * 2)
        for r in answers:
            if r["policy"] == policy and r["heard"] in classifier.ORDER:
                m[classifier.ORDER.index(r["style"]), classifier.ORDER.index(r["heard"])] += 1
        out.append(f"{information(m):.3f} bit" if m.sum() else "-")
    return out


def cut_table():
    """Both replies to a line cut to the shorter one (``analysis.cut``), by seed and by length."""
    found, rows = [], []
    for i, full in enumerate(VANILLA, 1):
        run, name = full.split("/")
        where = folder(run, "test", name) / "cut-J14.json"
        answers = read_json(where)["result"] if where.is_file() else []
        found.append(answers)
        rows.append((rf"\quad seed {i}", answers))
    pooled = [r for answers in found for r in answers] if all(found) else []
    bands = [
        (rf"\quad {low} words or more" if high >= 1000 else rf"\quad {low} to {high} words", low, high)
        for low, high in BANDS
    ]
    uncut = [whole(full) for full in VANILLA]
    rows = [("Cut to the same length", pooled), *rows]
    rows += [(label, [r for r in pooled if low <= r["words"] <= high]) for label, low, high in bands]
    rows.append(("Not shorter, not cut", [r for answers in uncut for r in answers]))
    rows += [(rf"\quad seed {i}", answers) for i, answers in enumerate(uncut, 1)]
    lines = []
    for label, answers in rows:
        cells = cut_rows(answers) if answers else [PENDING] * 6
        print("cut", label, len(answers) // 2, *cells, *heard_information(answers))
        lines += [r"\midrule"] if label.startswith("Not shorter") else []
        lines.append(f"{label} & {len(answers) // 2:,} & ".replace(",", "{,}") + " & ".join(cells) + r" \\")
    rows = lines
    note = r" \pending{} marks readings we do not have." if any(PENDING in x for x in rows) else ""
    return [
        r"\begin{table*}[t]",
        r"\caption{Recognition by Qwen3-14B for the untrained patient and Vanilla GRPO with length controlled (4B, 240 "
        r"test cases, \%, chance 25\%). Top: both replies to a clinician line are cut to the shorter length. "
        r"Bottom: whole replies, only lines where the reply of Vanilla GRPO is not shorter. Pairs is the number of "
        r"lines over the seeds. Brackets hold 95\% intervals over patients." + note + "}",
        r"\label{tab:cut}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{Manner}} & \multicolumn{3}{c}{\textbf{Case}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
        r" & Pairs & Untrained & Trained & Difference & Untrained & Trained & Difference \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    write("classifier", classifier_table(given()))
    write("voices", voices_table())
    write("voices_dev", voices_dev_table())
    write("cut", cut_table())


if __name__ == "__main__":
    main()
