"""How much of the lost voice does the reward explain by itself?

Price's equation splits the change of the mean of a property v of the replies into selection, the covariance of v with
the advantage inside a group, and everything else, such as what an update on one prompt does to the replies to others.
The reaction gives the exchange rate: its own covariance with the advantage and its gain over training say how far one
point of covariance moves a mean. With this rate, ``selected`` is the change of the voice that selection predicts, and
``observed`` is the change that took place between the first and the last 25 updates.

The voice of a reply is the probability of the assigned manner from the text classifier, always for patients that it was
not fitted to. ``fixed`` is fitted to the untrained patient's replies to the training questions. It goes stale as the
policy moves, so ``refitted`` is fitted anew to every 25 updates of the run. The runs with an identity reward are the
positive control. Everything is computed on stored training replies.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.price
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from ocd_bench.store import cached, read_json
from patientrsi.online import OWN_ADVANTAGE, credit
from patientrsi.protocol import SEEDS, K

from .acl_tables import write
from .classifier import FOLDS, ORDER, folds, tokens
from .cross import FOUR, OLD, RUNS
from .new_seeds import NEW
from .selection import WINDOW, advantages, bank, fit, interval, probability, store

STORE = RUNS / FOUR / "price"
VANILLA = [*(f"{OLD}/vanilla-{s}" for s in SEEDS), *(f"{FOUR}/vanilla-{s}" for s in NEW)]
ROWS = {
    "Vanilla": VANILLA,
    r"KL $0.01$": [f"{FOUR}/kl01-{s}" for s in SEEDS],
    r"KL $0.02$": [f"{FOUR}/kl02-{s}" for s in SEEDS],
    r"KL $0.05$": [f"{FOUR}/kl05-{s}" for s in SEEDS],
    r"Listen. $0.3$": [f"{FOUR}/listen03-{s}" for s in SEEDS],
    r"Listen. $1$": [f"{FOUR}/listen1-{s}" for s in SEEDS],
    r"Listen. $3$": [f"{FOUR}/listen3-{s}" for s in SEEDS],
    "Shuffled": [f"{FOUR}/shuffled-{s}" for s in SEEDS],
    "Identity": [f"{FOUR}/balanced-{s}" for s in SEEDS],
}
PROBES = ("fixed", "refitted")


def window(job):
    """Voice (both probes), reaction and advantage of the replies of one window: groups x replies."""
    import torch

    torch.set_num_threads(4)
    name, start = job
    items, style = bank()
    fold = folds(style)
    rows, reward, reaction = [], [], []
    for f in sorted((RUNS / name / "draws").glob("*.json"))[start : start + WINDOW]:
        d = json.loads(f.read_text())
        rows += d["replies"]
        reward += d["reward"]
        batch = [items[r["item_id"]] for r in d["replies"][:: 2 * K]]
        reaction += [
            x for it, r in zip(batch, d["records"], strict=True) for x in credit("vanilla", it, r, d["replies"])
        ]
    who = [items[r["item_id"]]["patient_id"] for r in rows]
    label, part = np.array([ORDER.index(style[p]) for p in who]), np.array([fold[p] for p in who])
    docs = [tokens(r["text"]) for r in rows]
    voice = {k: np.zeros(len(rows)) for k in PROBES}
    for f in range(FOLDS):
        inside, outside = np.flatnonzero(part != f), np.flatnonzero(part == f)
        if not len(outside):
            continue
        models = dict(
            fixed=torch.load(store(OLD, f), weights_only=False),
            refitted=fit([docs[i] for i in inside], label[inside]),
        )
        for k, model in models.items():
            voice[k][outside] = probability(model, [docs[i] for i in outside])[np.arange(len(outside)), label[outside]]
    r = np.array(reward, float).reshape(-1, K)
    own = name.split("/")[1].rsplit("-", 1)[0] in OWN_ADVANTAGE
    a = r if own else advantages(r)
    shaped = {k: v.reshape(-1, K) for k, v in dict(voice, reaction=np.array(reaction, float)).items()}
    return dict(
        who=who[::K],
        select={k: (a * (v - v.mean(1, keepdims=True))).mean(1).tolist() for k, v in shaped.items()},
        level={k: float(v.mean()) for k, v in shaped.items()},
    )


def rate(runs):
    """How far a mean moves between the first and the last window per point of mean covariance, from the reaction."""
    moved = np.mean([r[-1]["level"]["reaction"] - r[0]["level"]["reaction"] for r in runs])
    return moved / np.mean([np.mean([x for w in r for x in w["select"]["reaction"]]) for r in runs])


def compare(run, exchange):
    """Per probe the change of the voice that selection predicts, with an interval over patients, and the real one."""
    out = {}
    for k in PROBES:
        values, who = [x for w in run for x in w["select"][k]], [p for w in run for p in w["who"]]
        predicted = [100 * exchange * x for x in interval(values, who)]
        out[k] = dict(selected=predicted, observed=100 * (run[-1]["level"][k] - run[0]["level"][k]))
    return out


def table(found):
    """``found`` maps a label to the comparisons of its runs."""
    body = []
    for label, runs in found.items():
        cells = [rf"{label} & {len(runs)}"]
        for k in PROBES:
            low = min(r[k]["selected"][1] for r in runs)
            high = max(r[k]["selected"][2] for r in runs)
            mean = np.mean([r[k]["selected"][0] for r in runs])
            seen = np.mean([r[k]["observed"] for r in runs])
            cells.append(rf"${round(mean, 1) + 0.0:+.1f}\,{{\scriptstyle[{low:.1f},{high:.1f}]}}$ & ${seen:+.1f}$")
        body.append(" & ".join(cells) + r" \\")
    return [
        r"\begin{table}[t]",
        r"\caption{Change of the voice that the reward explains by itself, and the change that took place (training "
        r"replies of the first and the last 25 updates, 4B, points). The voice of a reply is the probability that the "
        r"text classifier gives to the assigned manner. Selected: its covariance with the advantage, at the "
        r"rate at which the reaction moves in Vanilla GRPO. Brackets hold the 95\% intervals over patients of all "
        r"runs. The classifier is fitted once to untrained replies or again to every 25 updates. "
        r"KL and Listen.\ add a KL penalty or a listener penalty of the given weight.}\label{tab:price}",
        r"\centering\footnotesize\setlength{\tabcolsep}{0.6pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{\textbf{Fitted once}} & \multicolumn{2}{c}{\textbf{Refitted}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"\textbf{Reward} & $n$ & Selected & Change & Selected & Change \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    STORE.mkdir(exist_ok=True)
    done = {k: [n for n in names if (RUNS / n / "done.json").exists()] for k, names in ROWS.items()}
    jobs = {(n, start): STORE / f"{n.replace('/', '-')}-{start}.json" for names in done.values() for n in names
            for start in range(0, 125, WINDOW)}  # fmt: skip
    with ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool:
        started = [pool.submit(measure, job, path) for job, path in jobs.items() if not path.exists()]
        for x in started:
            x.result()
    runs = {n: [read_json(jobs[n, s])["result"] for s in range(0, 125, WINDOW)] for ns in done.values() for n in ns}
    exchange = rate([runs[n] for n in VANILLA])
    found = {k: [compare(runs[n], exchange) for n in names] for k, names in done.items() if names}
    for label, names in done.items():
        for n, x in zip(names, found.get(label, []), strict=True):
            cells = [f"{k}: {x[k]['selected'][0]:+.2f} [{x[k]['selected'][1]:+.2f}, {x[k]['selected'][2]:+.2f}] "
                     f"observed {x[k]['observed']:+.1f}" for k in PROBES]  # fmt: skip
            print(f"{n:28s}", "  ".join(cells))
    write("price", table(found))


def measure(job, path):
    cached(path, dict(job=job, probes=PROBES), lambda: window(job))


if __name__ == "__main__":
    main()
