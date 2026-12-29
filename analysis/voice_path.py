"""Voice and reaction of the training replies along training, for runs that differ in what the reward says.

The classifier of ``analysis.selection`` was fitted on what the untrained patient says to the training questions and has
not seen the patient whose reply it reads. It names the manner of every stored training reply. PS comes from the
training reader. Nothing is sampled here and nothing is selected. The runs are complete runs only.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.voice_path
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from ocd_bench.spec import NULL
from ocd_bench.store import cached, read_json
from patientrsi.protocol import SEEDS

from .acl_tables import PAPER
from .classifier import FOLDS, ORDER, folds, tokens
from .cross import FOUR, OLD, RUNS
from .selection import bank, probability, store

WINDOW = 25
KINDS = {
    "Vanilla GRPO": (OLD, "vanilla"),
    "Shuffled reward": (FOUR, "shuffled"),
    "KL 0.05": (FOUR, "kl05"),
    "KL 0.01": (FOUR, "kl01"),
    "Identity reward": (FOUR, "balanced"),
}


def path(job):
    """Per window of updates: share of replies whose manner is named, mean PS and mean number of words."""
    run, name = job
    folder = RUNS / run / name
    files = sorted((folder / "draws").glob("*.json"))

    def compute():
        torch.set_num_threads(4)
        items, style = bank()
        fold = folds(style)
        models = [torch.load(store(OLD, f), weights_only=False) for f in range(FOLDS)]
        out = []
        for start in range(0, len(files), WINDOW):
            data = [read_json(f) for f in files[start : start + WINDOW]]
            rows = [(r["text"], items[r["item_id"]]["patient_id"]) for d in data for r in d["replies"]]
            hits = []
            for f, model in enumerate(models):
                part = [(t, p) for t, p in rows if fold[p] == f]
                guess = probability(model, [tokens(t) for t, _ in part]).argmax(1)
                hits += list(guess == np.array([ORDER.index(style[p]) for _, p in part]))
            ps = [r["ps"] for d in data for r in d["records"] if r["family"] != NULL]
            out.append([float(np.mean(hits)), float(np.mean(ps)), float(np.mean([len(t.split()) for t, _ in rows]))])
        return out

    return cached(RUNS / FOUR / "voice_path" / f"{run}--{name}.json", [run, name, WINDOW, len(files)], compute)


def draw(got, target):
    import matplotlib.pyplot as plt

    from .acl_figures import BLUE, GOLD, GREEN, RED, VIOLET, save

    looks = dict(zip(KINDS, ((GREEN, "-"), (VIOLET, "-"), (BLUE, "--"), (GOLD, "--"), (RED, "-")), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(3.44, 1.95), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.2, top=0.74, wspace=0.27)
    for i, (ax, label, limits) in enumerate(zip(axes, ("Voice (%)", "PS"), ((25, 85), (55, 95)), strict=True)):
        for kind, runs in got.items():
            color, line = looks[kind]
            y = 100 * np.array(runs)[:, :, i]
            x = (np.arange(y.shape[1]) + 0.5) * WINDOW
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, lw=0)
            ax.plot(x, y.mean(0), color=color, ls=line, lw=1.4, marker="o", ms=2.8, label=kind)
        ax.set(ylim=limits, xlim=(0, 125), xticks=(0, 50, 100))
        ax.set_title(label, fontsize=9.5, pad=3)
        ax.grid(axis="y")
        ax.tick_params(labelsize=8.5)
    fig.supxlabel("Update", fontsize=9, y=0.0)
    handles, labels = axes[0].get_legend_handles_labels()
    look = dict(ncol=3, fontsize=8, columnspacing=0.9, handlelength=1.4, handletextpad=0.4)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.04), **look)
    save(fig, target)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    jobs = {
        k: [(run, f"{kind}-{s}") for s in SEEDS if (RUNS / run / f"{kind}-{s}" / "done.json").exists()]
        for k, (run, kind) in KINDS.items()
    }
    flat = [j for js in jobs.values() for j in js]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        done = dict(zip(flat, pool.map(path, flat), strict=True))
    got = {k: [done[j] for j in js] for k, js in jobs.items() if js}
    for kind, runs in got.items():
        for j, run in zip(jobs[kind], runs, strict=True):
            print(f"{kind:16s} {j[1]:20s}", " | ".join(f"{100 * v:.1f} {100 * p:.1f} {w:.0f}" for v, p, w in run))
    (RUNS / FOUR / "voice_path" / "all.json").write_text(json.dumps(got))
    draw(got, PAPER / "figures" / "voice_path.pdf")


if __name__ == "__main__":
    main()
