"""Does the loss of voice extend to manners of speaking that no policy saw in training?

The design is that of the identical-reply count: 24 development cases, each asked to speak in four manners with the same
history, clinician line and seeds. Here the card describes four new manners instead. A classifier must tell from the
reply which of the four was asked for. The case is the same under all four, so it cannot help. Folds split cases.

    CUDA_VISIBLE_DEVICES=4 $OCD_PY -m analysis.unseen --fraction 0.15
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import mean

import numpy as np

from ocd_bench.spec import template
from ocd_bench.store import cached, read_json
from patientrsi import evaluate
from patientrsi.protocol import BASE, CONFIG, EVAL, EXP, ROOT, SEEDS

from .acl_stats import evaluation, paired
from .acl_tables import write
from .classifier import interval, predict, tokens
from .cross import EIGHT, FOUR, OLD, RUNS
from .depth import SKIPPED
from .new_seeds import NEW as LATER
from .soup import FRESH, RANK, WEIGHTS

# Fixed on 2026-12-28 before any reply was sampled. Same form as the four trained descriptions.
NEW = {
    "talkative": "talks a lot; adds side details and small stories and drifts away from the question",
    "formal": "polite and formal; chooses careful, precise words and avoids casual expressions",
    "anxious": "tense and unsure; hesitates, doubts own words and asks whether things are all right",
    "joking": "keeps a distance with humor; makes dry jokes and ironic remarks, also about own problems",
}
POLICIES = {
    "acl21": {
        "Untrained": ["base"],
        "SFT": [f"sft-{s}" for s in SEEDS],
        "DPO": [f"dpo-{s}" for s in SEEDS],
        "Vanilla GRPO": [f"vanilla-{s}" for s in SEEDS],
    },
    EIGHT: {
        "Untrained": ["base"],
        "Vanilla GRPO": [f"vanilla-{s}" for s in SEEDS],
        "KL penalty": [f"kl05-{s}" for s in SEEDS],
        "Intervention 3": [f"balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"sum50_75-{s}" for s in SEEDS],
    },
    # Runs of this folder are reported one by one, as soon as they are finished.
    FOUR: {"Untrained": ["base"]}
    | {
        f"{kind}-{s}": [f"{kind}-{s}"]
        for kind in (
            "vanilla",
            "vanilla_branch",
            "balanced",
            "staged",
            "soft50",
            "soft75",
            *SKIPPED,
            *WEIGHTS,
            *FRESH,
            "pair",
            "withdpo",
            "withsft",
            "kl01",
            "kl02",
            "kl05",
            "shuffled",
            "listen03",
            "listen1",
            "listen3",
            "chosen",
            "chosen2",
            "rubric",
            "manner",
            "generic",
        )
        for s in (*SEEDS, *LATER)
    },
}
FOLDS = 6
WORKERS, THREADS = 8, 4  # the number of threads moves the accuracy by about 0.1 points, so it is fixed


def swap(rows):
    """The same prompts with each trained manner replaced by a new one."""
    styles = template()["styles"]
    pair = dict(zip(styles, NEW, strict=True))
    out = []
    for r in rows:
        old = r["item_id"].rsplit("_", 1)[1]
        system, before = r["messages"][0]["content"], f"Conversation style: {styles[old]}"
        if system.count(before) != 1:
            raise ValueError("The manner must be described exactly once")
        text = system.replace(before, f"Conversation style: {NEW[pair[old]]}")
        messages = [dict(r["messages"][0], content=text), *r["messages"][1:]]
        out.append(dict(r, messages=messages, manner=pair[old]))
    return out


def recognized(replies, order):
    """Accuracy per case. ``replies``: case, manner and text. Cases stay whole in every fold."""
    cases = sorted({r["case"] for r in replies})
    fold = {c: int(i) % FOLDS for i, c in zip(np.random.default_rng(5).permutation(len(cases)), cases, strict=True)}
    docs, label = [tokens(r["text"]) for r in replies], np.array([order.index(r["manner"]) for r in replies])
    group, hit = np.array([fold[r["case"]] for r in replies]), {c: [] for c in cases}
    for f in range(FOLDS):
        inside, outside = np.flatnonzero(group != f), np.flatnonzero(group == f)
        guess = predict([docs[i] for i in inside], label[inside], [docs[i] for i in outside])
        for i, g in zip(outside, guess, strict=True):
            hit[replies[i]["case"]].append(g == label[i])
    return {c: float(np.mean(v)) for c, v in hit.items()}


def identical(replies):
    """Percent of identical pairs of replies to one line, for the same manner and for two different ones."""
    by = {}
    for r in replies:
        by.setdefault(r["line"], {}).setdefault(r["manner"], []).append(r["text"].strip())
    same = [mean(a == b for t in m.values() for a, b in combinations(t, 2)) for m in by.values()]
    other = [mean(a == b for t, u in combinations(m.values(), 2) for a in t for b in u) for m in by.values()]
    return 100 * mean(same), 100 * mean(other)


def reply(row, manner, text):
    """What the measures need of a reply. ``line`` names the clinician line, whichever manner the patient has."""
    return dict(
        case=case(row["item_id"]), line=(row["item_id"].rsplit("_", 1)[0], row["side"]), manner=manner, text=text
    )


def recognize_all(jobs):
    """``recognized`` for many (replies, order) at once. Processes start fresh, since this one may have used CUDA."""
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(recognized, *zip(*jobs, strict=True)))


def case(item):
    return "-".join(item.split("-")[:2])


# How the table calls the runs that are reported one by one.
KINDS = {
    "vanilla": "Vanilla GRPO",
    "vanilla_branch": "Repeated",
    "balanced": "Intervention 3",
    "staged": "Intervention 7",
    "soft50": r"Adapter $\times 0.50$",
    "soft75": r"Adapter $\times 0.75$",
    **{k: f"No layers {v.start + 1}--{v.stop}" for k, v in SKIPPED.items()},
    **{k: rf"Sum, ${a:g}+{b:g}$" for k, (a, b) in WEIGHTS.items()},
    **{k: rf"Sum, run {SEEDS.index(s) + 1}" for k, s in FRESH.items()},
    "pair": r"Vanilla $+$ Vanilla",
    "withdpo": r"Vanilla $+$ DPO",
    "withsft": r"Vanilla $+$ SFT",
    "kl01": r"KL, $\lambda=0.01$",
    "kl02": r"KL, $\lambda=0.02$",
    "kl05": r"KL, $\lambda=0.05$",
    "shuffled": "Shuffled reward",
    "listen03": r"Listener, $\gamma=0.3$",
    "listen1": r"Listener, $\gamma=1$",
    "listen3": r"Listener, $\gamma=3$",
    "chosen": "Full-reward SFT, 1",
    "chosen2": "Full-reward SFT, 2",
    "rubric": "Rubric reward",
    "manner": "Manner in the reward",
    "generic": "Generic reward",
}


def policies():
    """Label -> names. Runs of the cross-patient folders count once all runs of the label are trained."""
    found = POLICIES[CONFIG["run"]]
    if CONFIG["run"] not in (FOUR, EIGHT):
        return found
    ready = lambda names: all((ROOT / n / "done.json").is_file() for n in names)  # noqa: E731
    return {k: v for k, v in found.items() if k in ("Untrained", "Vanilla GRPO") or ready(v)}


def sample(engine, name, rows, tag=""):
    path = ROOT / "unseen" / f"{name}{tag}.json"
    return cached(path, [BASE, EVAL, name, rows], lambda: [o["text"] for o in engine().generate(rows, name)])


def trained(engine, name):
    """Replies of the same design under the four trained manners. Those of the main runs are stored already."""
    own = ("balanced", "sum", "kl")  # the 8B runs whose replies this analysis samples itself
    if (CONFIG["run"] == FOUR and name != "base") or (CONFIG["run"] == EIGHT and name.startswith(own)):
        cards, bank = evaluate.design("dev", "persona")
        rows = evaluate.prompts(cards, bank, "base", "persona")
        texts = sample(engine, name, rows, "-trained")
        return [reply(r, r["item_id"].rsplit("_", 1)[1], t) for r, t in zip(rows, texts, strict=True)]
    if CONFIG["run"] == FOUR:
        name = f"{OLD}/base"
    if CONFIG["run"] == EIGHT:
        name = f"{OLD}/q8" if name == "base" else f"{EIGHT}/{name}"
    folder = evaluation("dev", name, "persona")
    draws = [r for f in sorted(folder.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    if not draws:
        raise SystemExit(f"No replies of {name} under the trained manners yet. The new ones are stored.")
    return [reply(r, r["item_id"].rsplit("_", 1)[1], r["text"]) for r in draws]


def unseen(engine, name):
    cards, bank = evaluate.design("dev", "persona")
    rows = swap(evaluate.prompts(cards, bank, "base", "persona"))
    texts = sample(engine, name, rows)
    return [reply(r, r["manner"], t) for r, t in zip(rows, texts, strict=True)]


def groups(labels):
    """Runs of one kind share a row. Names one by one are ``kind-seed``: "vanilla-20261210" is seed 4."""
    out = {}
    for label in labels:
        kind, _, seed = label.rpartition("-")
        if kind in KINDS:
            out.setdefault(kind, []).append((label, [*SEEDS, *LATER].index(int(seed)) + 1))
    rows = []
    for kind, runs in out.items():
        numbers = [n for _, n in runs]
        seeds = f"seed {numbers[0]}" if len(runs) == 1 else f"seeds {', '.join(map(str, numbers))}"
        rows.append((f"{KINDS[kind]}, {seeds}", [label for label, _ in runs]))
    return rows


def table(got):
    """``got``: size -> "policy, kind" -> entry of the summary. The size may also name single runs of that size."""

    def cells(size, labels, kind):
        found = [got[size][f"{label}, {kind}"] for label in labels]
        delta = mean(x["delta"] for x in found)
        low, high = found[0]["delta_ci"] if len(found) == 1 else (f(x["delta"] for x in found) for f in (min, max))
        left, right = "[]" if len(found) == 1 else "()"
        change = "" if labels == ["Untrained"] else f"${delta:+.1f}$\\,${left}{low:+.1f},{high:+.1f}{right}$"
        same, other = (mean(v) for v in zip(*(pair for x in found for pair in x["identical"]), strict=True))
        return f"${mean(x['mean'] for x in found):.1f}$ & {change} & ${same:.1f}$ & ${other:.1f}$"

    def block(size):
        labels = list(dict.fromkeys(k.rsplit(", ", 1)[0] for k in got[size]))
        rows = groups(labels) if "," in size else [(x, [x]) for x in labels]
        head = [r"\midrule", rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{Qwen3-{size}}}}} \\"]
        return head + [
            rf"{name} & {cells(size, runs, 'trained')} & {cells(size, runs, 'new')} "
            rf"& ${mean(got[size][f'{x}, new']['words'] for x in runs):.0f}$ \\"
            for name, runs in rows
        ]

    return [
        r"\begin{table*}[t]",
        r"\caption{Do manners that no policy saw in training disappear too? Accuracy of a classifier (\%, chance 25\%) "
        r"when 24 development cases are each played in four manners. New manners are talkative, formal, anxious and "
        r"joking. Diff.\ is the difference to the untrained patient, with 95\% intervals over cases. Same and Other "
        r"are the shares of identical pairs of replies (\%) within one manner and across two. Words is the mean length "
        r"of a reply. Trained models average three seeds in the first two blocks. In the last block, a row with "
        r"several seeds gives their range in parentheses instead. A sum adds the updates of Vanilla GRPO and "
        r"intervention 3 with the two weights (0.5 and 0.75 "
        r"with run 2 or 3 of intervention 3). The last three rows add halves of two updates. "
        r"At 8B, the identity reward and the sum add notes that name the manner (Appendix~\ref{app:sum-eight}).}"
        r"\label{tab:unseen}",
        r"\centering\footnotesize\setlength{\tabcolsep}{1.7pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\textbf{Trained manners}} & \multicolumn{5}{c}{\textbf{New manners}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-10}",
        r"\textbf{Method} & Acc. & Diff. & Same & Other & Acc. & Diff. & Same & Other & Words \\",
        *(line for size in got for line in block(size)),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fraction", type=float, default=0.15)
    p.add_argument("--table", action="store_true", help="only write the table from the stored summary")
    args = p.parse_args()
    if args.table:
        paths = {
            size: RUNS / run / "unseen" / "summary.json"
            for size, run in (("4B", OLD), ("8B", EIGHT), ("4B, further runs", FOUR))
        }
        return write("unseen", table({k: json.loads(v.read_text()) for k, v in paths.items() if v.is_file()}))
    made = []

    def engine():
        if not made:
            EXP["rank"] = RANK  # a sum of two adapters has twice the rank, and smaller adapters fit as well
            made.append(evaluate.Generator(args.fraction))
        return made[0]

    kinds = {"trained": (list(template()["styles"]), trained), "new": (list(NEW), unseen)}
    # Sample everything first, so that the GPU is free while the classifier runs.
    names = {(label, kind): found for label, found in policies().items() for kind in kinds}
    replies = {(k, n): kinds[k[1]][1](engine, n) for k, found in names.items() for n in found}
    made.clear()
    scores = dict(zip(replies, recognize_all([(r, kinds[k[1]][0]) for (k, _), r in replies.items()]), strict=True))
    out, start = {}, {}
    for (label, kind), found in names.items():
        rows_of, each = [replies[(label, kind), n] for n in found], [scores[(label, kind), n] for n in found]
        if label == "Untrained":
            start[kind] = each[0]
        pooled = {c: mean(x[c] for x in each) for c in each[0]}
        d = paired(each, [start[kind]] * len(each))
        entry = interval(list(pooled.values())) | dict(
            seeds=[100 * mean(x.values()) for x in each],
            delta=100 * d["delta"],
            delta_ci=[100 * v for v in d["ci"]],
            words=mean(len(r["text"].split()) for rows in rows_of for r in rows),
            identical=[identical(rows) for rows in rows_of],
        )
        out[f"{label}, {kind}"] = entry
        print(
            f"{label:13s} {kind:8s} {entry['mean']:.1f} [{entry['ci'][0]:.1f}, {entry['ci'][1]:.1f}] seeds "
            f"{[round(v, 1) for v in entry['seeds']]} minus untrained {entry['delta']:+.1f} "
            f"[{entry['delta_ci'][0]:.1f}, {entry['delta_ci'][1]:.1f}] words {entry['words']:.1f}",
            flush=True,
        )
    (ROOT / "unseen" / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
