"""Do patients whose assigned manner is lost speak without a manner, or do they share one?

Two listeners who know only the untrained patient name a manner for the replies of a trained policy: the likelihoods of
the untrained policy (``analysis.same_replies``, 24 development cases), and the text classifier fitted to the replies of
the untrained patient in other cases (60 development cases). If the manners were still told apart, the picks would
follow the card. If the voice had become neutral, no manner would prevail.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.shared_voice
    PATIENT_CONFIG=eight.yaml $OCD_PY -m analysis.shared_voice --size 8B  # prints the likelihoods of the 8B runs
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from ocd_bench.store import cached
from patientrsi.protocol import SEEDS

from .acl_figures import OUTPUT, save
from .acl_tables import write
from .acl_voices import ORDER, heat
from .classifier import FOLDS, folds, load, predict, tokens
from .cross import EIGHT, FOUR, OLD, RUNS
from .distance import KIND, crossed
from .new_seeds import NEW
from .same_replies import START, stored

GRPO = [*(f"{OLD}/vanilla-{s}" for s in SEEDS), *(f"{FOUR}/vanilla-{s}" for s in NEW)]
STORE = RUNS / FOUR / "shared_voice"
LENGTHS = (9, 16, 26, 41)  # words at which the groups of equal length begin


def confusion(replies, scores):
    """Share (%) of the replies of each assigned manner (rows) that sound most like each manner (columns)."""
    seen = {m: Counter() for m in ORDER}
    for r, s in zip(replies, scores, strict=True):
        seen[r["manner"]][max(ORDER, key=lambda m: s[f"{m}|{r['side']}"])] += 1
    return [[100 * seen[a][b] / seen[a].total() for b in ORDER] for a in ORDER]


def matched(replies, scores, base, base_scores):
    """Picks (%) in the replies of nine or more words, and those of the untrained patient at the same lengths.

    The untrained patient has almost no shorter replies to compare with.
    """

    def heard(rows, likelihoods):
        picks = [max(ORDER, key=lambda m: s[f"{m}|{r['side']}"]) for r, s in zip(rows, likelihoods, strict=True)]
        size = np.digitize([len(r["text"].split()) for r in rows], LENGTHS)
        return np.array([[p == m for m in ORDER] for p in picks], float), size

    (own, size), (other, width) = heard(replies, scores), heard(base, base_scores)
    parts = [i for i in range(1, len(LENGTHS) + 1) if (size == i).any() and (width == i).any()]
    weight = np.array([(size == i).sum() for i in parts])
    expected = np.array([other[width == i].mean(0) for i in parts])
    return 100 * own[np.isin(size, parts)].mean(0), 100 * weight @ expected / weight.sum()


def by_likelihood(full):
    scores = stored(START, KIND, "scores") if full == START else crossed(full, START)
    return scores and confusion(stored(full, KIND, "replies"), scores)


def by_words(full):
    """The same table for the classifier. It never sees a case that it was fitted to."""

    def compute():
        import torch

        torch.set_num_threads(4)  # the number of threads moves the accuracy by about 0.1 points, so it is fixed
        (replies, style), (source, _) = load(full, "dev"), load(START, "dev")
        fold, picks = folds(style), np.zeros((len(ORDER), len(ORDER)))
        for f in range(FOLDS):
            known = [r for r in source if fold[r["patient"]] != f]
            new = [r for r in replies if fold[r["patient"]] == f]
            labels = np.array([ORDER.index(style[r["patient"]]) for r in known])
            guess = predict([tokens(r["text"]) for r in known], labels, [tokens(r["text"]) for r in new])
            for r, g in zip(new, guess, strict=True):
                picks[ORDER.index(style[r["patient"]]), int(g)] += 1
        return (100 * picks / picks.sum(1, keepdims=True)).tolist()

    path = STORE / f"words-{full.replace('/', '-')}.json"
    cached(path, dict(policy=full, listener=START), compute)
    return json.loads(path.read_text())["result"]


def draw(target, shown, rows):
    """One matrix per policy. ``shown`` maps titles to confusions."""
    import matplotlib.pyplot as plt

    height = 0.1 + 1.325 * rows
    fig, axes = plt.subplots(rows, len(shown) // rows, figsize=(219 / 72, height), sharex=True, sharey=True)
    for ax, (title, found) in zip(axes.flat, shown.items(), strict=True):
        heat(ax, np.array(found))
        ax.set_title(title, size=8.8, pad=3)
    edges = dict(left=0.175, right=0.995, top=1 - 0.19 / height, bottom=0.165 / height)
    fig.subplots_adjust(**edges, wspace=0.07, hspace=0.2)
    save(fig, target)


def table(found):
    """``found`` maps a label to the confusions of both listeners. A row shows the picks over all assigned manners."""

    def cells(confused):
        if confused is None:
            return ["--"] * 5
        share = np.array(confused).mean(0)
        top = share.argmax()
        picks = [rf"\textbf{{{v:.0f}}}" if i == top and v > 35 else f"${v:.0f}$" for i, v in enumerate(share)]
        return [*picks, f"${np.trace(confused) / 4:.0f}$"]

    names = " & ".join(m[:3].capitalize() + "." for m in ORDER)
    return [
        r"\begin{table}[t]",
        r"\caption{Which manner prevails after Vanilla GRPO at 4B? Two listeners who know only the untrained patient "
        r"name a manner for each reply, one from the likelihoods (24 development cases) and one with the text "
        r"classifier, fitted to untrained replies in other cases (60 cases). The columns give the share of each answer "
        r"(\%, bold above 35) and how often it is the assigned manner (Hit). Each manner is assigned equally "
        r"often.}\label{tab:shared-voice}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{\textbf{Likelihoods}} & \multicolumn{5}{c}{\textbf{Classifier}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
        rf"\textbf{{Policy}} & {names} & Hit & {names} & Hit \\",
        r"\midrule",
        *(rf"{label} & " + " & ".join(cells(a) + cells(b)) + r" \\" for label, (a, b) in found.items()),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("4B", "8B"), default="4B")
    if p.parse_args().size == "8B":
        for full in (START, *(f"{EIGHT}/vanilla-{s}" for s in SEEDS)):
            x = by_likelihood(full)
            print(f"{full:26s} hit {np.trace(x) / 4:.1f} picks of {ORDER}", np.mean(x, 0).round(1).tolist())
        return
    STORE.mkdir(exist_ok=True)
    names = {"Untrained": START, **{f"Seed {i}": n for i, n in enumerate(GRPO, 1)}}
    with ProcessPoolExecutor(len(names), mp_context=get_context("spawn")) as pool:
        words = dict(zip(names, pool.map(by_words, names.values()), strict=True))
    likely = {label: by_likelihood(full) for label, full in names.items()}
    for label in names:
        for kind, x in (("likelihoods", likely[label]), ("classifier", words[label])):
            if x:
                print(f"{label:10s} {kind:12s} hit {np.trace(x) / 4:.1f} picks", np.round(np.mean(x, 0), 1).tolist())
    base = stored(START, KIND, "replies"), stored(START, KIND, "scores")
    for label, full in names.items():
        if full != START and likely[label]:
            own, expected = matched(stored(full, KIND, "replies"), crossed(full, START), *base)
            print(f"{label:10s} from nine words on", own.round(1).tolist(), "expected", expected.round(1).tolist())
    write("shared_voice", table({k: (likely[k], words[k]) for k in names}))
    titles = {"Untrained": "Untrained", "Seed 1": "GRPO, seed 1", "Seed 3": "GRPO, seed 3"}
    draw(OUTPUT / "shared_voice.pdf", {t: likely[k] for k, t in titles.items()}, 1)
    runs = {k: v for k, v in likely.items() if k != "Untrained" and v}
    if len(runs) == len(GRPO):
        draw(OUTPUT / "shared_voice_seeds.pdf", runs, 2)


if __name__ == "__main__":
    main()
