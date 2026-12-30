"""Can a plain text classifier tell the four manners of speaking apart from a policy's own replies?

A multinomial logistic regression on words and word pairs is trained on the policy's replies and tested on held-out
patients: five folds with the four manners in equal parts. It needs no judge. A high score means that the manners
differ, not that they sound like real patients. ``inputs`` classifies the clinician's lines instead, which already
hint at the manner, so guessing (25%) is not the score of a patient who ignores it.

    bash scripts/run.sh analysis.classifier 4b merged-20261207 ...
"""

import re
from collections import Counter, defaultdict
from itertools import pairwise
from statistics import mean

import numpy as np
import torch

from ocd_bench.store import cached
from patientrsi.evaluate import SEEDS, STYLES, design, load_replies, store

ORDER = list(STYLES)
FOLDS = 5


def tokens(text):
    """Words, closing marks and pairs of neighbors."""
    seen = re.findall(r"[a-z']+|[.!?…]+", text.lower().replace("’", "'"))
    return seen + [f"{a} {b}" for a, b in pairwise(seen)]


def folds(style, seed=5):
    """Patient -> fold, with the same number of every manner in each."""
    rng, out = np.random.default_rng(seed), {}
    for s in ORDER:
        ids = sorted(p for p, v in style.items() if v == s)
        out |= {ids[j]: i % FOLDS for i, j in enumerate(rng.permutation(len(ids)))}
    return out


def matrix(docs, vocabulary, weight):
    rows, cols, vals = [], [], []
    for i, doc in enumerate(docs):
        found = [(vocabulary[t], 1 + np.log(c)) for t, c in Counter(doc).items() if t in vocabulary]
        size = np.sqrt(sum((v * weight[j]) ** 2 for j, v in found)) or 1
        rows += [i] * len(found)
        cols += [j for j, _ in found]
        vals += [v * weight[j] / size for j, v in found]
    return torch.sparse_coo_tensor([rows, cols], vals, (len(docs), len(vocabulary)), dtype=torch.float32).coalesce()


def predict(train, labels, test, penalty=1.0):
    seen = Counter(t for doc in train for t in set(doc))
    vocabulary = {t: i for i, t in enumerate(sorted(t for t, c in seen.items() if c >= 5))}
    weight = np.array([1 + np.log((1 + len(train)) / (1 + seen[t])) for t in vocabulary])
    x, y = matrix(train, vocabulary, weight), torch.tensor(labels)
    w = torch.zeros(len(vocabulary), len(ORDER), requires_grad=True)
    b = torch.zeros(len(ORDER), requires_grad=True)
    fit = torch.optim.LBFGS([w, b], max_iter=60, history_size=10, line_search_fn="strong_wolfe")

    def loss():
        fit.zero_grad()
        value = torch.nn.functional.cross_entropy(torch.sparse.mm(x, w) + b, y, reduction="sum")
        value = (value + 0.5 / penalty * w.square().sum()) / len(train)
        value.backward()
        return value

    fit.step(loss)
    with torch.no_grad():
        return (torch.sparse.mm(matrix(test, vocabulary, weight), w) + b).argmax(1).tolist()


def accuracy(texts, style):
    """Patient -> share of its (patient, text) pairs that get the right manner."""
    fold, docs = folds(style), [tokens(t) for _, t in texts]
    labels = [ORDER.index(style[p]) for p, _ in texts]
    hit = defaultdict(list)
    for f in range(FOLDS):
        inside = [i for i, (p, _) in enumerate(texts) if fold[p] != f]
        outside = [i for i, (p, _) in enumerate(texts) if fold[p] == f]
        guess = predict([docs[i] for i in inside], [labels[i] for i in inside], [docs[i] for i in outside])
        for i, g in zip(outside, guess, strict=True):
            hit[texts[i][0]].append(g == labels[i])
    return {p: mean(v) for p, v in hit.items()}


def classify(split, policy, seed):
    cards, items, replies = load_replies(split, policy, seed)
    owner = {it["item_id"]: it["patient_id"] for it in items}
    texts = [(owner[r["item_id"]], r["text"]) for r in replies]
    style = {p: cards[p]["style"] for p in set(owner.values())}
    return cached(store(split, policy, seed) / "classifier.json", [FOLDS, texts], lambda: accuracy(texts, style))


def inputs(split):
    """The same classifier on what the clinician says."""
    cards, items = design(split)
    texts = [(it["patient_id"], it[line]) for it in items for line in ("line_a", "line_b")]
    return accuracy(texts, {p: cards[p]["style"] for p, _ in texts})


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="*")
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--inputs", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.inputs:
        print("clinician lines", round(100 * mean(inputs(args.split).values()), 1))
    for policy in args.policies:
        found = [round(100 * mean(classify(args.split, policy, seed).values()), 1) for seed in SEEDS]
        print(args.split, policy, *found, flush=True)


if __name__ == "__main__":
    main()
