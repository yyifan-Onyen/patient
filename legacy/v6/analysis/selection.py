"""Does the reaction reward select against the voice, or does it only leave the voice unprotected?

GRPO pushes the policy toward the better replies of a group. If those replies carry less of the assigned manner than the
others, the reward itself selects against the voice. If they carry as much, the voice can only drift. We measure the
manner in every stored training reply with the classifier of ``analysis.classifier``, trained on what the untrained
model says on the same training questions. A patient's replies are always scored by a classifier that has not seen the
patient. For a policy that is free at every prompt, the direct effect of one update on a property v of its replies is
proportional to the covariance of the advantage with v (the selection term of Price's equation), and it is zero in a
silent group. Everything here is computed on training replies and selects nothing.

Two controls show what the test can see: ``reward`` is the covariance with the run's own reward, and ``placebo``
shuffles the advantages inside each group. Fit the classifier once, then score any number of runs side by side.

    $OCD_PY -m analysis.selection --base acl21
    $OCD_PY -m analysis.selection acl21/vanilla-20261207 --base acl21
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from ocd_bench import bench
from ocd_bench.store import read_json
from patientrsi.online import OWN_ADVANTAGE
from patientrsi.protocol import CONFIG, ROOT, K

from .classifier import FOLDS, ORDER, folds, matrix, tokens

RUNS = ROOT.parent
WINDOW = 25


def fit(docs, labels, penalty=1.0):
    """The classifier of ``classifier.predict``, returned as its vocabulary and weights."""
    seen = Counter(t for d in docs for t in set(d))
    vocabulary = {t: i for i, t in enumerate(sorted(t for t, c in seen.items() if c >= 5))}
    weight = np.array([1 + np.log((1 + len(docs)) / (1 + seen[t])) for t in vocabulary])
    x, y = matrix(docs, vocabulary, weight), torch.tensor(labels)
    w = torch.zeros(len(vocabulary), len(ORDER), requires_grad=True)
    b = torch.zeros(len(ORDER), requires_grad=True)
    step = torch.optim.LBFGS([w, b], max_iter=60, history_size=10, line_search_fn="strong_wolfe")

    def loss():
        step.zero_grad()
        value = torch.nn.functional.cross_entropy(torch.sparse.mm(x, w) + b, y, reduction="sum")
        value = (value + 0.5 / penalty * w.square().sum()) / len(docs)
        value.backward()
        return value

    step.step(loss)
    return dict(vocabulary=vocabulary, weight=weight, w=w.detach(), b=b.detach())


def probability(model, docs):
    x = matrix(docs, model["vocabulary"], model["weight"])
    return (torch.sparse.mm(x, model["w"]) + model["b"]).softmax(1).numpy()


def count(text):
    return len(re.findall(r"[a-z']+", text.lower().replace("’", "'")))


def advantages(reward):
    """Normalized rewards of the groups in the last axis, zero where all replies earned the same."""
    r = np.asarray(reward, float)
    sd = r.std(-1, ddof=1, keepdims=True)
    return np.where(sd > 1e-6, (r - r.mean(-1, keepdims=True)) / np.maximum(sd, 1e-6), 0.0)


def at_length(v, words):
    """``v`` without what the length of a reply explains inside its group (one slope for all groups)."""
    x = np.log1p(words)
    x, y = x - x.mean(-1, keepdims=True), v - v.mean(-1, keepdims=True)
    return y - x * (x * y).sum() / max((x * x).sum(), 1e-9)


def interval(values, patients, rounds=2000, seed=21):
    """Mean over groups with a 95% interval over patients."""
    total, n = defaultdict(float), Counter()
    for v, p in zip(values, patients, strict=True):
        total[p] += v
        n[p] += 1
    ids = sorted(total)
    t, c = np.array([total[p] for p in ids]), np.array([n[p] for p in ids])
    pick = np.random.default_rng(seed).integers(0, len(ids), (rounds, len(ids)))
    low, high = np.quantile(t[pick].sum(1) / c[pick].sum(1), [0.025, 0.975])
    return t.sum() / c.sum(), low, high


def bank():
    """Training items and the manner of every training patient."""
    cards, items = bench.load(CONFIG, "train")
    return {it["item_id"]: it for it in items}, {p: c["style"] for p, c in cards.items()}


def train_fold(job):
    base, f = job
    torch.set_num_threads(4)
    items, style = bank()
    fold = folds(style)
    rows = [r for r in untrained(base) if fold[items[r["item_id"]]["patient_id"]] != f]
    model = fit(
        [tokens(r["text"]) for r in rows], [ORDER.index(style[items[r["item_id"]]["patient_id"]]) for r in rows]
    )
    torch.save(model, store(base, f))


def store(base, f):
    folder = RUNS / base / "classifier"
    folder.mkdir(exist_ok=True)
    return folder / f"selection-fold-{f}.pt"


def untrained(base):
    files = sorted((RUNS / base / "preferences").glob("sample-*.json"))
    return [r for f in files for r in read_json(f)["result"]["replies"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", metavar="RUN/NAME")
    p.add_argument("--base", required=True, help="run folder with the untrained model's replies to training questions")
    args = p.parse_args()
    missing = [(args.base, f) for f in range(FOLDS) if not store(args.base, f).exists()]
    if missing:
        with ProcessPoolExecutor(FOLDS, mp_context=get_context("spawn")) as pool:
            list(pool.map(train_fold, missing))
    torch.set_num_threads(4)
    items, style = bank()
    fold = folds(style)
    owner = lambda r: items[r["item_id"]]["patient_id"]  # noqa: E731
    models = [torch.load(store(args.base, f), weights_only=False) for f in range(FOLDS)]

    def voice(rows):
        out, part = np.zeros(len(rows)), np.array([fold[owner(r)] for r in rows])
        for f in range(FOLDS):
            at = np.flatnonzero(part == f)
            if len(at):
                prob = probability(models[f], [tokens(rows[i]["text"]) for i in at])
                out[at] = prob[np.arange(len(at)), [ORDER.index(style[owner(rows[i])]) for i in at]]
        return out

    base = untrained(args.base)
    before = voice(base)
    print(f"untrained, {len(base)} replies: probability of the assigned manner {before.mean():.3f}")
    for name in args.names:
        rows, reward, update = [], [], []
        files = sorted((RUNS / name / "draws").glob("*.json"))
        for u, f in enumerate(files, 1):
            d = json.loads(f.read_text())
            rows += d["replies"]
            reward += d["reward"]
            update += [u] * (len(d["replies"]) // K)
        reward, update = np.array(reward, float).reshape(-1, K), np.array(update)
        v, words = voice(rows).reshape(-1, K), np.array([count(r["text"]) for r in rows]).reshape(-1, K)
        # The gated interventions stored their final advantages, all other runs their rewards.
        own = name.split("/")[1].rsplit("-", 1)[0] in OWN_ADVANTAGE
        a, first = reward if own else advantages(reward), rows[::K]
        data = dict(
            voice=v, a=a, who=np.array([owner(r) for r in first]), active=np.abs(a).sum(1) > 0,
            select=(a * v).mean(1), fair=(a * at_length(v, words)).mean(1), reward=(a * reward).mean(1),
            placebo=(np.random.default_rng(7).permuted(a, axis=1) * v).mean(1),
        )  # fmt: skip
        inside = data["active"]
        spread = v[inside].std(1, ddof=0).mean()
        print(f"\n{name}: {len(files)} updates, {inside.mean():.0%} of groups have a gradient")
        print(f"  largest possible selection in a group about {100 * spread:.1f} (its spread of voice)")
        for start in range(0, len(files), WINDOW):
            line(f"updates {start + 1}-{start + WINDOW}", data, (update > start) & (update <= start + WINDOW))
        everything = np.ones(len(update), bool)
        line("all updates", data, everything)
        for key in ("reward", "placebo"):
            m, low, high = interval(data[key], data["who"])
            print(f"  {key:8s} {100 * m:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]")
        r = correlation(a[inside], v[inside])
        print(f"  correlation of advantage and voice inside groups with a gradient {r:+.3f}", flush=True)
        parts = [(update > start) & (update <= start + WINDOW) for start in range(0, len(files), WINDOW)]
        out = dict(
            untrained=before.mean(), updates=len(files), active=inside.mean(), correlation=r,
            voice=[v[w].mean() for w in parts],
            **{key: interval(data[key], data["who"]) for key in ("select", "fair", "reward", "placebo")},
        )  # fmt: skip
        file = RUNS / args.base / "classifier" / f"selection-{name.replace('/', '-')}.json"
        file.write_text(json.dumps(out, default=float))


def correlation(a, v):
    a, v = a - a.mean(1, keepdims=True), v - v.mean(1, keepdims=True)
    return (a * v).sum() / np.sqrt((a * a).sum() * (v * v).sum())


def line(label, data, w):
    cells = []
    for key in ("select", "fair"):
        m, low, high = interval(data[key][w], data["who"][w])
        cells.append(f"{100 * m:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]")
    print(
        f"  {label:15s} voice {data['voice'][w].mean():.3f}  selection {cells[0]}  at equal length {cells[1]}  "
        f"with a gradient {data['active'][w].mean():.0%}"
    )


if __name__ == "__main__":
    main()
