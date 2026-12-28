"""Can a simple text classifier tell the four manners of speaking apart from a policy's own replies?

A reader model may favor one answer and depends on the wording of its question. This check has neither problem. For
each policy, a multinomial logistic regression on words and word pairs is trained on that policy's replies and tested
on held-out patients (five folds, four manners in every fold, chance 25%). ``--words`` keeps only the first words of
every reply, which removes length. A high score means that the manners differ, not that they sound like real patients.
It was added after the reader results were known.
"""

import argparse
import json
import re
from collections import Counter
from itertools import pairwise

import numpy as np
import torch

from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.protocol import ROOT, SEEDS, K
from patientrsi.traits import STYLES, folder

ORDER = list(STYLES)
FOLDS = 5
POLICIES = {
    "untrained": ["acl21/base"],
    **{m: [f"acl21/{m}-{s}" for s in SEEDS] for m in ("sft", "dpo", "vanilla", "anchor")},
}


def tokens(text, words=None):
    seen = re.findall(r"[a-z']+|[.!?…]+", text.lower().replace("’", "'"))
    if words:
        kept, n = [], 0
        for t in seen:
            n += t[0].isalpha()
            if n > words:
                break
            kept.append(t)
        seen = kept
    return seen + [f"{a} {b}" for a, b in pairwise(seen)]


def folds(style, seed=5):
    """Patients in five folds with the same number of every manner."""
    rng, out = np.random.default_rng(seed), {}
    for s in ORDER:
        ids = sorted(p for p, v in style.items() if v == s)
        for i, j in enumerate(rng.permutation(len(ids))):
            out[ids[j]] = i % FOLDS
    return out


def matrix(docs, vocabulary, weight):
    rows, cols, vals = [], [], []
    for i, doc in enumerate(docs):
        found = [(vocabulary[t], 1 + np.log(c)) for t, c in Counter(doc).items() if t in vocabulary]
        size = np.sqrt(sum((v * weight[j]) ** 2 for j, v in found)) or 1
        for j, v in found:
            rows.append(i), cols.append(j), vals.append(v * weight[j] / size)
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
        return (torch.sparse.mm(matrix(test, vocabulary, weight), w) + b).argmax(1).numpy()


def score(replies, style, words=None):
    """Share of held-out replies assigned to the right manner, per patient."""
    fold, hit = folds(style), {}
    docs = [tokens(r["text"], words) for r in replies]
    label = np.array([ORDER.index(style[r["patient"]]) for r in replies])
    group = np.array([fold[r["patient"]] for r in replies])
    for f in range(FOLDS):
        inside, outside = np.flatnonzero(group != f), np.flatnonzero(group == f)
        guess = predict([docs[i] for i in inside], label[inside], [docs[i] for i in outside])
        for i, g in zip(outside, guess, strict=True):
            hit.setdefault(replies[i]["patient"], []).append(g == label[i])
    return {p: float(np.mean(v)) for p, v in hit.items()}


def interval(values, rounds=5000, seed=21):
    v, rng = np.array(values), np.random.default_rng(seed)
    low, high = np.quantile(v[rng.integers(0, len(v), (rounds, len(v)))].mean(1), [0.025, 0.975])
    return dict(mean=100 * v.mean(), ci=[100 * low, 100 * high])


def load(full, split):
    run, name = full.split("/")
    cards, items = design(split, "core")
    owner = {it["item_id"]: it["patient_id"] for it in items}
    draws = [
        r for f in sorted(folder(run, split, name).glob("sample-*.json")) for r in read_json(f)["result"]["replies"]
    ]
    if len(draws) != 2 * K * len(items):
        raise ValueError(f"Incomplete draws: {full}")
    return [dict(text=r["text"], patient=owner[r["item_id"]]) for r in draws], {
        p: cards[p]["style"] for p in set(owner.values())
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--words", type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    out = ROOT / "classifier"
    out.mkdir(exist_ok=True)
    for full in args.names:
        replies, style = load(full, args.split)
        by = score(replies, style, args.words)
        s = interval(list(by.values()))
        tag = f"{args.split}-{full.replace('/', '-')}-{args.words or 'all'}"
        (out / f"{tag}.json").write_text(json.dumps(s | dict(by=by, replies=len(replies))))
        print(f"{tag:46s} {s['mean']:.1f} [{s['ci'][0]:.1f}, {s['ci'][1]:.1f}]", flush=True)


if __name__ == "__main__":
    main()
