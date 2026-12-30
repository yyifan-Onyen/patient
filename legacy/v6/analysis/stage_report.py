"""Figure and table on stage directions: when the identity reward brings them up, and what the replies sound like
without them (``analysis.stage``, ``analysis.spoken``). The table is on the test set once all 8B seeds are read there.

    $OCD_PY -m analysis.stage_report
"""

from statistics import mean

import numpy as np

from ocd_bench.spec import NULL
from ocd_bench.store import read_json
from patientrsi.protocol import SEEDS, K

from .acl_tables import PAPER
from .cross import EIGHT, FOUR, OLD, RUNS, load
from .stage import plain, spoken, unspoken

RUN = {"4B": (OLD, FOUR), "8B": (EIGHT, EIGHT)}  # folder of Vanilla GRPO, folder of intervention 3
WINDOW = 10
SPOKEN = {FOUR: f"{FOUR}-spoken", EIGHT: f"{EIGHT}-spoken"}
SUM = {FOUR: f"{FOUR}-sum", EIGHT: f"{EIGHT}-sum"}


def trace(run, name):
    """Per update: share of marked replies and mean PS of the contrast items, or None for an unfinished run."""
    if not (RUNS / run / name / "done.json").exists():
        return None
    out = []
    for f in sorted((RUNS / run / name / "draws").glob("*.json")):
        d = read_json(f)
        ps = [r["ps"] for r in d["records"] if r["family"] != NULL]
        out.append((mean(unspoken(r["text"]) for r in d["replies"]), mean(ps)))
    return np.array(out)


def favored(run, name, rounds=5000, seed=1):
    """Does unspoken text earn more within a group? Three means over groups with 95% intervals and group counts: the
    difference in score and in advantage between replies with and without it, and the correlation of the advantage with
    the number of unspoken words."""
    out = {"speaker": [], "advantage": [], "length": []}
    for f in sorted((RUNS / run / name / "draws").glob("*.json")):
        d = read_json(f)
        texts = [r["text"] for r in d["replies"]]
        extra = [len(plain(t).split()) - len(spoken(t).split()) for t in texts]
        parts = [np.reshape(x, (-1, K)) for x in ([unspoken(t) for t in texts], extra, d["speaker"], d["reward"])]
        for mark, words, score, advantage in zip(*parts, strict=True):
            if 0 < mark.sum() < K:
                for key, v in (("speaker", score), ("advantage", advantage)):
                    out[key].append(v[mark].mean() - v[~mark].mean())
            if words.std() > 0 and advantage.std() > 0:
                out["length"].append(np.corrcoef(words, advantage)[0, 1])
    rng = np.random.default_rng(seed)

    def summary(x):
        x = np.array(x)
        means = x[rng.integers(0, len(x), (rounds, len(x)))].mean(1)
        return [float(x.mean()), *map(float, np.quantile(means, [0.025, 0.975])), len(x)]

    return {k: summary(v) if v else None for k, v in out.items()}


def smooth(x):
    """Means over ``WINDOW`` updates and the middle of each window."""
    n = len(x) // WINDOW
    return (np.arange(n) + 0.5) * WINDOW, x[: n * WINDOW].reshape(n, WINDOW).mean(1)


def draw(traces, target):
    import matplotlib.pyplot as plt

    from .acl_figures import GREEN, RED, save

    fig, axes = plt.subplots(2, 2, figsize=(3.44, 2.75), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.15, top=0.85, wspace=0.1, hspace=0.16)
    for j, size in enumerate(RUN):
        for label, color in (("Vanilla GRPO", GREEN), ("Identity reward", RED)):
            for k, x in enumerate(traces[size, label]):
                for i, row in enumerate(axes):
                    look = dict(color=color, lw=1.3, ls=("-", "--", ":")[k], label=label if k == 0 else None)
                    row[j].plot(*smooth(100 * x[:, i]), **look)
        axes[0][j].set_title(f"Qwen3-{size}", fontsize=9.5, pad=3)
    axes[0][0].set(ylim=(-4, 104), yticks=(0, 50, 100), xlim=(0, 125), xticks=(0, 50, 100))
    axes[1][0].set(ylim=(55, 100), yticks=(60, 80, 100))
    axes[0][0].set_ylabel("Not spoken (%)", fontsize=8.5)
    axes[1][0].set_ylabel("PS", fontsize=8.5)
    for ax in axes.flat:
        ax.grid(axis="y")
        ax.tick_params(labelsize=8.5)
    fig.supxlabel("Update", fontsize=9, y=0.0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    look = dict(ncol=2, fontsize=8, columnspacing=1.2, handlelength=1.6, handletextpad=0.4)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.02), **look)
    save(fig, target)


def cells(size, split, sources):
    """Mean over the policies, as sampled and spoken: marked, DA, manner, classifier."""
    raw, said, share, clear, words = [], [], [], [], []
    for run, name in sources:
        stage = RUNS / RUN[size][1] / "stage" / f"{split}-{run}-{name}.json"
        kept = RUNS / RUN[size][1] / "classifier" / f"{split}-{run}-{name}-all.json"
        kept = kept if kept.exists() else RUNS / run / "classifier" / kept.name
        x = read_json(stage)
        share.append(x["marked"]), words.append(x["mean"]), clear.append(read_json(kept)["mean"])
        raw.append(load(run, name, split))
        # Without stage directions there is nothing to read again.
        said.append(load(SPOKEN[RUN[size][1]], name, split) or (raw[-1] if x["marked"] < 0.5 else None))
    if any(x is None for x in raw + said):
        return None
    both = [f"{100 * mean(x[k] for x in part):.1f}" for k in ("DA", "manner") for part in (raw, said)]
    return [f"{mean(share):.1f}", *both, f"{mean(clear):.1f}", f"{mean(words):.1f}"]


def table(rows, split, seeds):
    text = "test set" if split == "test" else "60 development cases"
    runs = "three seeds" if seeds == 3 else "two seeds" if seeds == 2 else "the first seed"
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{x}}}}}" for x in ("DA", "Manner", "Classifier"))
    return "\n".join(
        [
            r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
            rf"\caption{{Replies as sampled and their spoken words alone, 8B, {text}, {runs} (\%). "
            r"Unspoken is the share of replies with a stage direction or a note. For each measure, the left value is "
            r"for the replies as sampled and the right one for the spoken words alone. DA and Manner are read by "
            r"Qwen3-14B.}\label{tab:spoken}",
            r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}l" + "c" * 7 + r"@{}}\toprule",
            rf" & \textbf{{Unspoken}} & {head} \\\midrule",
            *(f"{label} & " + " & ".join(f"${v}$" for v in values) + r" \\" for label, values in rows.items()),
            r"\bottomrule\end{tabular}}",
            r"\end{table}",
            "",
        ]
    )


def main():
    traces = {}
    for size, (old, new) in RUN.items():
        for label, run, kind in (("Vanilla GRPO", old, "vanilla"), ("Identity reward", new, "balanced")):
            found = [x for s in SEEDS if (x := trace(run, f"{kind}-{s}")) is not None]
            traces[size, label] = found
            for x in found:
                at, share = smooth(100 * x[:, 0])
                print(size, label, " ".join(f"{int(a)}:{v:.0f}" for a, v in zip(at, share, strict=True)))
    draw(traces, PAPER / "figures" / "stage.pdf")
    for s in SEEDS:
        if (RUNS / EIGHT / f"balanced-{s}" / "done.json").exists():
            print("8B, unspoken text within a group,", s, favored(EIGHT, f"balanced-{s}"))
    done = {x: [s for s in SEEDS if load(SPOKEN[EIGHT], f"sum50_75-{s}", x)] for x in ("test", "dev")}
    split = "test" if len(done["test"]) == len(SEEDS) else "dev"
    seeds, run = done[split], SUM[EIGHT] if split == "test" else EIGHT
    rows = {
        "Untrained": cells("8B", split, [(EIGHT, "base")]),
        "Vanilla GRPO": cells("8B", split, [(EIGHT, f"vanilla-{s}") for s in seeds]),
        "Identity reward": cells("8B", split, [(run, f"balanced-{s}") for s in seeds]),
        "Sum of two updates": cells("8B", split, [(run, f"sum50_75-{s}") for s in seeds]),
    }
    (PAPER / "tables" / "spoken.tex").write_text(table(rows, split, len(seeds)))
    for label, values in rows.items():
        print(f"{label:20s}", *values)


if __name__ == "__main__":
    main()
