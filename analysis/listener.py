"""How many replies does a listener need to tell the four manners of a patient apart?

A single reply may say little about the manner while a session says enough. We take the likelihoods of
``analysis.information`` and add them over replies to different clinician lines of the same patient. The ideal
listener picks the manner under which all of them together are most likely. It knows the policy, so no human or
model listener can be right more often on average. Replies to different lines are drawn independently here, each
after its own history. ``--text`` adds a listener who does not know the policy: the scores that the classifier of
``analysis.unseen`` gives to the same number of replies in the same design are added instead.

    $OCD_PY -m analysis.listener
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ocd_bench.store import cached, read_json
from patientrsi import evaluate
from patientrsi.protocol import SEEDS

from . import unseen
from .acl_stats import evaluation
from .acl_tables import PAPER
from .classifier import logits, tokens
from .cross import EIGHT, FOUR, OLD, RUNS
from .new_seeds import NEW

COUNTS = tuple(range(1, 13))  # there are twelve lines per patient
TOSSES = 400
GOAL = 0.9
POLICIES = {
    "4B": {
        "Untrained": [f"{OLD}/base"],
        "SFT": [f"{OLD}/sft-{s}" for s in SEEDS],
        "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
        "Vanilla GRPO": [*(f"{OLD}/vanilla-{s}" for s in SEEDS), *(f"{FOUR}/vanilla-{s}" for s in NEW)],
        "Intervention 3": [f"{FOUR}/balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
    },
    "8B": {
        "Untrained": [f"{EIGHT}/base"],
        "Vanilla GRPO": [f"{EIGHT}/vanilla-{s}" for s in SEEDS],
        "Intervention 3": [f"{EIGHT}/balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"{EIGHT}/sum50_75-{s}" for s in SEEDS],
    },
}


def stored(full, kind):
    """Case -> manner -> array (line, draw, manner asked) of log likelihoods, or None if the scores are missing."""
    folder = RUNS / (EIGHT if full.startswith(EIGHT) else FOUR) / "information"
    paths = [folder / f"{full.replace('/', '--')}-{kind}-{part}.json" for part in ("replies", "scores")]
    if not all(p.exists() for p in paths):
        return None
    replies, scores = (json.loads(p.read_text())["result"] for p in paths)
    return arrange(replies, scores)


def arrange(replies, scores):
    manners = list(dict.fromkeys(r["manner"] for r in replies))
    out = {}
    for r, s in zip(replies, scores, strict=True):
        case, line = "-".join(r["context"].split("-")[:2]), (r["context"], r["side"])
        place = out.setdefault(case, {}).setdefault(manners.index(r["manner"]), {})
        place.setdefault(line, []).append([s[f"{m}|{r['side']}"] for m in manners])
    return {c: {m: np.array(list(lines.values())) for m, lines in by.items()} for c, by in out.items()}


def spoken(full, kind):
    """The replies of a policy when 24 cases are each played in four manners, eight per line."""
    run, name = full.split("/")
    cards, bank = evaluate.design("dev", "persona")
    rows = evaluate.prompts(cards, bank, "base", "persona")
    path = RUNS / run / "unseen" / f"{name}{'-trained' if kind == 'trained' else ''}.json"
    if kind == "new":
        rows = unseen.swap(rows)
    if path.exists():
        manners = [r["manner"] if kind == "new" else r["item_id"].rsplit("_", 1)[1] for r in rows]
        return [unseen.reply(r, m, t) for r, m, t in zip(rows, manners, read_json(path)["result"], strict=True)]
    if kind == "new":
        return []
    folder = evaluation("dev", f"{OLD}/q8" if full == f"{EIGHT}/base" else full, "persona")
    draws = [r for f in sorted(folder.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    return [unseen.reply(r, r["item_id"].rsplit("_", 1)[1], r["text"]) for r in draws]


def scored(replies):
    """Case -> manner -> array (line, draw, manner asked) of the scores of a classifier that never saw the case."""
    order = list(dict.fromkeys(r["manner"] for r in replies))
    cases = sorted({r["case"] for r in replies})
    fold = {
        c: int(i) % unseen.FOLDS for i, c in zip(np.random.default_rng(5).permutation(len(cases)), cases, strict=True)
    }
    docs, label = [tokens(r["text"]) for r in replies], np.array([order.index(r["manner"]) for r in replies])
    group, out = np.array([fold[r["case"]] for r in replies]), {}
    for f in range(unseen.FOLDS):
        inside, outside = np.flatnonzero(group != f), np.flatnonzero(group == f)
        found = logits([docs[i] for i in inside], label[inside], [docs[i] for i in outside])
        found = found - np.logaddexp.reduce(found, axis=1, keepdims=True)
        for i, x in zip(outside, found, strict=True):
            r = replies[i]
            out.setdefault(r["case"], {}).setdefault(int(label[i]), {}).setdefault(r["line"], []).append(x)
    return {c: {m: np.array(list(v.values())) for m, v in by.items()} for c, by in out.items()}


def place(full, kind):
    return RUNS / FOUR / "information" / "listener" / f"{full.replace('/', '--')}-{kind}.json"


def text(full, kind):
    """Case -> accuracy of the classifier after 1, 2, ... replies, stored per policy. None without replies."""
    if not (replies := spoken(full, kind)):
        return None
    got = cached(
        place(full, kind),
        [replies, TOSSES],
        lambda: {c: list(map(float, v)) for c, v in heard(scored(replies)).items()},
    )
    return {c: np.array(v) for c, v in got.items()}


def texts(jobs):
    """``text`` of many (policy, kind) at once. The number of threads moves the accuracy slightly, so it is fixed."""
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = str(unseen.THREADS)
    with ProcessPoolExecutor(unseen.WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(zip(jobs, pool.map(text, *zip(*jobs, strict=True)), strict=True))


def heard(cases, seed=0):
    """Case -> accuracy after 1, 2, ... replies to different lines in random order. Ties count by their share."""
    rng, out = np.random.default_rng(seed), {}
    for case, by in cases.items():
        rows = []
        for manner, x in by.items():
            lines, draws, _ = x.shape
            order = rng.permuted(np.tile(np.arange(lines), (TOSSES, 1)), axis=1)
            total = np.cumsum(x[order, rng.integers(0, draws, order.shape)], axis=1)
            best = np.isclose(total, total.max(-1, keepdims=True))
            rows.append((best[..., manner] / best.sum(-1)).mean(0))
        out[case] = np.mean(rows, axis=0)
    return out


def needed(curve):
    """The smallest number of replies with an accuracy of at least GOAL, or None."""
    return next((n for n, a in zip(COUNTS, curve, strict=True) if a >= GOAL), None)


def interval(curves, rounds=10_000, seed=1):
    """95% interval over patients of the mean over the runs. ``curves`` holds one case -> accuracy per run."""
    cases = sorted(curves[0])
    table = np.array([[c[k] for k in cases] for c in curves]).mean(0)
    picks = np.random.default_rng(seed).integers(0, len(cases), (rounds, len(cases)))
    return np.percentile(table[picks].mean(1), [2.5, 97.5], axis=0)


def draw(got, target):
    """Accuracy by the number of replies heard: ideal observer (top), classifier on new manners (bottom)."""
    import matplotlib.pyplot as plt

    from .acl_figures import GREEN, INK, RED, save

    looks = {"Untrained": (INK, "-"), "Vanilla GRPO": (GREEN, "-"), "Sum of two updates": (RED, "--")}
    panels = (("trained", "Ideal observer (%)"), ("new, text", "Classifier (%)"))
    fig, axes = plt.subplots(2, 2, figsize=(3.44, 3.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.135, top=0.855, wspace=0.1, hspace=0.16)
    for row, (kind, label) in zip(axes, panels, strict=True):
        for ax, size in zip(row, POLICIES, strict=True):
            for policy, (color, line) in looks.items():
                if not (runs := got.get(f"{size}, {policy}, {kind}")):
                    continue
                runs = 100 * np.array(runs)
                ax.fill_between(COUNTS, runs.min(0), runs.max(0), color=color, alpha=0.18, lw=0)
                ax.plot(COUNTS, runs.mean(0), ls=line, marker="o", color=color, lw=1.4, ms=2.8, label=policy)
            ax.axhline(25, color="#748298", lw=0.8, ls=(0, (3, 2)))
            ax.set(ylim=(20, 103), yticks=(25, 50, 75, 100), xlim=(0.5, 12.5), xticks=(1, 4, 8, 12))
            ax.grid(axis="y")
            ax.tick_params(labelsize=8.5)
            if kind == "trained":
                ax.set_title(f"Qwen3-{size}", fontsize=9.5, pad=3)
        row[0].set_ylabel(label, fontsize=8.5)
    axes[0][1].text(12.3, 27, "guessing", ha="right", fontsize=7.5, color="#5b6779")
    fig.supxlabel("Replies of the patient that are heard", fontsize=9, y=0.0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    look = dict(ncol=3, fontsize=8, columnspacing=0.9, handlelength=1.4, handletextpad=0.4)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.02), **look)
    save(fig, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--text", action="store_true", help="also compute the classifier for policies without a stored curve"
    )
    args = p.parse_args()
    out = {}
    every = {(size, label): names for size, policies in POLICIES.items() for label, names in policies.items()}

    def add(size, label, kind, heards):
        curves = [np.mean(list(h.values()), axis=0) for h in heards]
        pooled, (low, high) = np.mean(curves, axis=0), interval(heards)
        out[f"{size}, {label}, {kind}"] = [list(map(float, c)) for c in curves]
        print(
            f"{size} {label:19s} {kind:13s}",
            " ".join(
                f"{n}:{100 * pooled[n - 1]:.1f}[{100 * low[n - 1]:.1f},{100 * high[n - 1]:.1f}]" for n in (1, 2, 6, 12)
            ),
            f"| replies for {GOAL:.0%}: {[needed(c) for c in curves]}, mean {needed(pooled)}",
            "| after twelve:",
            [round(100 * float(c[-1]), 1) for c in curves],
            flush=True,
        )

    for (size, label), names in every.items():
        for kind in ("trained", "new"):
            found = [x for n in names if (x := stored(n, kind))]
            if len(found) == len(names):
                add(size, label, kind, [heard(x) for x in found])
    jobs = [(n, k) for names in every.values() for n in names for k in ("trained", "new")]
    curves = {j: x for j, x in texts([j for j in jobs if args.text or place(*j).exists()]).items() if x}
    for (size, label), names in every.items():
        for kind in ("trained", "new"):
            if all((n, kind) in curves for n in names):
                add(size, label, f"{kind}, text", [curves[n, kind] for n in names])
    (RUNS / FOUR / "information" / "listener.json").write_text(json.dumps(out))
    draw(out, PAPER / "figures" / "listener.pdf")


if __name__ == "__main__":
    main()
