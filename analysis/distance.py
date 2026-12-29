"""How far does a policy move from the untrained one, and does the distance decide whether it keeps the voice?

The stored likelihoods of ``analysis.information`` and ``analysis.same_replies`` give both directions of the divergence,
in nats per reply and at the reply's own prompt (24 development cases, trained manners, 4B):

    out     KL(policy || untrained), over the replies of the policy. This is what the penalty of GRPO holds down.
    back    KL(untrained || policy), over the replies of the untrained policy.

A listener who only knows the untrained patient also hears the replies of the policy. ``heard`` says how often it names
the assigned manner, ``sure`` how much probability it gives to its best guess, and ``picks`` which manners it names. If
the replies of a policy had become neutral, it would no longer be sure.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.distance
"""

import argparse
import json
from collections import Counter
from math import exp
from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_figures import OUTPUT
from .acl_tables import write
from .cross import FOUR, OLD, load
from .information import measures, summary
from .same_replies import FOLDER, START, found, stem, stored

KIND = "trained"
ROWS = {
    "Untrained": [START],
    "Vanilla GRPO": [f"{OLD}/vanilla-{s}" for s in SEEDS],
    r"\quad 50 updates": [f"{OLD}/vanilla-{s}@50" for s in SEEDS],
    r"\quad KL $0.01$": [f"{FOUR}/kl01-{s}" for s in SEEDS],
    r"\quad KL $0.02$": [f"{FOUR}/kl02-{s}" for s in SEEDS],
    r"\quad KL $0.05$": [f"{FOUR}/kl05-{s}" for s in SEEDS],
    r"\quad listener $0.3$": [f"{FOUR}/listen03-{s}" for s in SEEDS],
    r"\quad listener $1$": [f"{FOUR}/listen1-{s}" for s in SEEDS],
    r"\quad listener $3$": [f"{FOUR}/listen3-{s}" for s in SEEDS],
    r"\quad shuffled": [f"{FOUR}/shuffled-{s}" for s in SEEDS],
    "SFT": [f"{OLD}/sft-{s}" for s in SEEDS],
    "SFT, rewarded": [f"{FOUR}/chosen-{s}" for s in SEEDS],
    r"\quad second round": [f"{FOUR}/chosen2-{s}" for s in SEEDS],
    "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
    "Identity": [f"{FOUR}/balanced-{s}" for s in SEEDS],
    "Sum": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
}


def own(replies, scores):
    """Log likelihood of every reply at its own prompt."""
    return [s[f"{r['manner']}|{r['side']}"] for r, s in zip(replies, scores, strict=True)]


def divergence(replies, by_writer, by_other):
    """KL(writer || other) in nats per reply, from the writer's replies."""
    return mean(a - b for a, b in zip(own(replies, by_writer), own(replies, by_other), strict=True))


def listen(replies, scores):
    """What a listener names for replies whose likelihoods ``scores`` it computes under every manner."""
    manners = sorted({r["manner"] for r in replies})
    right, sure, picks = [], [], Counter()
    for r, s in zip(replies, scores, strict=True):
        under = [s[f"{m}|{r['side']}"] for m in manners]
        top = max(under)
        best = manners[under.index(top)]
        right.append(best == r["manner"])
        sure.append(1 / sum(exp(x - top) for x in under))
        picks[best] += 1
    return dict(heard=100 * mean(right), sure=100 * mean(sure), picks={m: picks[m] / len(replies) for m in manners})


def confusion(replies, scores, order):
    """Share (%) of the replies of each assigned manner (rows) that sound most like each manner (columns)."""
    seen = {m: Counter() for m in order}
    for r, s in zip(replies, scores, strict=True):
        seen[r["manner"]][max(order, key=lambda m: s[f"{m}|{r['side']}"])] += 1
    return [[100 * seen[a][b] / seen[a].total() for b in order] for a in order]


def draw(target, seeds, rows):
    """What a listener who knows only the untrained patient hears, before training and after Vanilla GRPO."""
    import matplotlib.pyplot as plt
    import numpy as np

    from .acl_figures import save
    from .acl_voices import ORDER, heat

    shown = {"Untrained": START, **{f"GRPO, seed {i}": f"{OLD}/vanilla-{SEEDS[i - 1]}" for i in seeds}}
    height = 0.1 + 1.325 * rows
    fig, axes = plt.subplots(rows, len(shown) // rows, figsize=(219 / 72, height), sharex=True, sharey=True)
    for ax, (title, full) in zip(axes.flat, shown.items(), strict=True):
        scores = stored(START, KIND, "scores") if full == START else crossed(full, START)
        heat(ax, np.array(confusion(stored(full, KIND, "replies"), scores, ORDER)))
        ax.set_title(title, size=8.8, pad=3)
    left = 0.2 if rows > 1 else 0.175
    fig.subplots_adjust(left=left, right=0.995, top=1 - 0.19 / height, bottom=0.165 / height, wspace=0.07, hspace=0.2)
    save(fig, target)


def crossed(speaker, judge):
    path = FOLDER / f"{stem(speaker)}--by--{stem(judge)}-{KIND}.json"
    return json.loads(path.read_text())["result"] if path.exists() else None


def values(full):
    """What is known of one run, or None as long as a part of it is not scored."""
    if full == START:
        replies, scores = stored(START, KIND, "replies"), stored(START, KIND, "scores")
        read = load(OLD, "base", "dev")
        bits = summary(measures(replies, scores))["voice"]["mean"]
        same = dict(out=0.0, back=0.0, slope=100.0, bits=bits, DA=100 * read["DA"], manner=100 * read["manner"])
        return same | listen(replies, scores)
    out, back = crossed(full, START), crossed(START, full)
    if out is None or back is None:
        return None
    replies, scores = stored(full, KIND, "replies"), stored(full, KIND, "scores")
    run, name = full.split("/")
    read = load(run, name, "dev")
    return dict(
        out=divergence(replies, scores, out),
        back=divergence(stored(START, KIND, "replies"), stored(START, KIND, "scores"), back),
        bits=summary(measures(replies, scores))["voice"]["mean"],
        slope=100 * found(full, KIND)["untrained"]["slope"],
        DA=100 * read["DA"],
        manner=100 * read["manner"],
        **listen(replies, out),
    )


DIGITS = dict(DA=1, out=0, back=0, bits=2, slope=0, heard=0, manner=1)


def table(got):
    """One line per kind of run. A kind shows the seeds that are scored and says how many there are."""
    body = [
        rf"{label} & {len(v)} & " + " & ".join(f"${mean(x[k] for x in v):.{d}f}$" for k, d in DIGITS.items()) + r" \\"
        for label, v in got.items()
        if v
    ]
    return [
        r"\begin{table}[t]",
        r"\caption{Distance from the untrained patient and what is left of the manner (4B, trained manners, $n$ runs). "
        r"Out is $\mathrm{KL}(\pi\,\|\,\pi_0)$ on replies of the policy, which the penalty holds down, and Back is "
        r"$\mathrm{KL}(\pi_0\,\|\,\pi)$ on untrained replies, both in nats per reply on 24 development cases. Bits is "
        r"the information about the manner (Table~\ref{tab:information}), and Slope the share of the margin between "
        r"manners that is kept (\%, Figure~\ref{fig:same-replies}). Heard is how often a listener who knows only the "
        r"untrained patient names the assigned manner (\%). DA and Man.\ (recognition by Qwen3-14B) are read on 60 "
        r"development cases (\%).}\label{tab:distance}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"\textbf{Policy} & $n$ & DA & Out & Back & Bits & Slope & Heard & Man. \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    got = {label: [x for n in names if (x := values(n))] for label, names in ROWS.items()}
    for label, found_ in got.items():
        for x in found_:
            print(f"{label:28s}", {k: round(v, 2) for k, v in x.items() if k != "picks"})
            print(" " * 28, {m: round(v, 2) for m, v in x["picks"].items()})
    write("distance", table(got))
    draw(OUTPUT / "shared_voice.pdf", (1, 3), 1)
    draw(OUTPUT / "shared_voice_seeds.pdf", (1, 2, 3), 2)


if __name__ == "__main__":
    main()
