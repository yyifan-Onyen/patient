"""Can a simple text classifier tell the four manners of speaking apart from a policy's own replies?

A reader model may favor one answer and depends on the wording of its question. This check has neither problem. For
each policy, a multinomial logistic regression on words and word pairs is trained on that policy's replies and tested
on held-out patients (five folds, four manners in every fold, chance 25%). ``--words`` keeps only the first words of
every reply, which removes length. A high score means that the manners differ, not that they sound like real patients.
``--source`` trains on another policy's replies instead: do the manners still sound the way they did there?
``--inputs`` classifies what the patient is given, not what it says. The case text already hints at the manner, so 25%
is guessing but not the score of a patient that ignores the manner. All of this was added after the reader results were
known.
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


def tokens(text, words=None, skip=0):
    """Words, marks and word pairs. ``skip`` drops the first words and the marks among them, then ``words`` counts."""
    seen = re.findall(r"[a-z']+|[.!?…]+", text.lower().replace("’", "'"))
    if words or skip:
        kept, n = [], 0
        for t in seen:
            n += t[0].isalpha()
            if words and n > skip + words:
                break
            if n > skip:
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


def logits(train, labels, test, penalty=1.0):
    """Scores of the four manners for each text in ``test``, fitted on ``train``."""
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
        return (torch.sparse.mm(matrix(test, vocabulary, weight), w) + b).numpy()


def predict(train, labels, test, penalty=1.0):
    return logits(train, labels, test, penalty).argmax(1)


def score(replies, style, words=None, source=None, skip=0):
    """Share of held-out replies assigned to the right manner, per patient. ``source`` gives other training replies."""
    fold, hit, source = folds(style), {}, source or replies

    def prepare(rows):
        docs = [tokens(r["text"], words, skip) for r in rows]
        label = np.array([ORDER.index(style[r["patient"]]) for r in rows])
        return docs, label, np.array([fold[r["patient"]] for r in rows])

    docs, label, group = prepare(replies)
    given, known, part = prepare(source)
    for f in range(FOLDS):
        inside, outside = np.flatnonzero(part != f), np.flatnonzero(group == f)
        guess = predict([given[i] for i in inside], known[inside], [docs[i] for i in outside])
        for i, g in zip(outside, guess, strict=True):
            hit.setdefault(replies[i]["patient"], []).append(g == label[i])
    return {p: float(np.mean(v)) for p, v in hit.items()}


def inputs(split):
    """What the prompt tells the patient, without the description of the manner."""
    cards, items = design(split, "core")
    parts = {k: [] for k in ("patient_history", "clinician_history", "clinician_line", "facts")}
    seen = set()
    for it in items:
        p, card = it["patient_id"], cards[it["patient_id"]]
        for speaker, k in (("patient", "patient_history"), ("therapist", "clinician_history")):
            text = " ".join(t["text"] for t in it["prefix"] if t["speaker"] == speaker)
            if text and (k, p, text) not in seen:
                seen.add((k, p, text))
                parts[k].append(dict(patient=p, text=text))
        parts["clinician_line"] += [dict(patient=p, text=it[k]) for k in ("line_a", "line_b")]
        if p not in seen:
            seen.add(p)
            parts["facts"].append(dict(patient=p, text=" ".join(f["text"] for f in card["facts"])))
    return parts, {p: cards[p]["style"] for p in {it["patient_id"] for it in items}}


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
    p.add_argument("names", nargs="*", metavar="RUN/NAME")
    p.add_argument("--source", metavar="RUN/NAME")
    p.add_argument("--inputs", action="store_true")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--words", type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    out = ROOT / "classifier"
    out.mkdir(exist_ok=True)

    def report(tag, replies, style, source=None):
        by = score(replies, style, args.words, source)
        s = interval(list(by.values()))
        (out / f"{tag}.json").write_text(json.dumps(s | dict(by=by, replies=len(replies))))
        print(f"{tag:58s} {s['mean']:.1f} [{s['ci'][0]:.1f}, {s['ci'][1]:.1f}]", flush=True)

    size = args.words or "all"
    if args.inputs:
        parts, style = inputs(args.split)
        for k, rows in parts.items():
            report(f"{args.split}-inputs-{k}-{size}", rows, style)
    source = load(args.source, args.split)[0] if args.source else None
    trained = f"-from-{args.source.replace('/', '-')}" if args.source else ""
    for full in args.names:
        report(f"{args.split}-{full.replace('/', '-')}-{size}{trained}", *load(full, args.split), source)


if __name__ == "__main__":
    main()
