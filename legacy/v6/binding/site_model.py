"""A conditional position model. No answer list, task grammar or phrase dictionary.

The label for a public location comes from an accepted answer in the
original direct survey. A position predictor may use only ranks, the erased
context or the observed sentence. Sparse slot features never receive a
speaker ID, condition, relation label or another episode member.
"""

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from .involution import TOKEN, Input
from .locate import pool
from .propagate import collect

KINDS = ("rank", "pattern", "surface")
LEX = re.compile(TOKEN.pattern + r"|[^\s\w]")
DEGREE = 6


def window(center, tokens, stems, display):
    flags = {}
    for direction in (-1, 1):
        context = []
        for distance in range(1, DEGREE + 1):
            j = center + direction * distance
            w = tokens[j] if 0 <= j < len(tokens) else "^"
            context.append(w)
            scale = 1 / math.sqrt(distance)
            for a in (1, 2):
                if len(context) >= a:
                    key = f"{display}:{direction}:{distance}:{a}:" + " ".join(context[-a:])
                    flags[key] = scale
            if 0 <= j < len(tokens) and j in stems:
                flags[f"slot:{direction}:{distance}"] = scale
            if w == "^":
                break
    return flags


def gaps(center, positions, links):
    flags = {}
    # Distance via zero or one jump between copies of an observed token.
    # Every member of a repeated type is considered, including punctuation-free function words.
    for direction in (-1, 1):
        near = [abs(center - j) for j in positions if (j - center) * direction > 0]
        jump = [abs(center - j) + gap for j, gap in links if (j - center) * direction > 0]
        for mode, values in (("direct", near), ("jump", jump)):
            v = min(values, default=1 << 20)
            flags[f"{mode}(bin):{direction}:{min(20, v)}"] = 1.0
            flags[f"{mode}(inv):{direction}"] = 1 / math.sqrt(v)
    return flags


def vectorize(history, query):
    h = Input("", "", history, query)
    names = pool(h)
    words = LEX.findall(history.lower())
    count = Counter(words)
    chosen = {w: i for i, w in enumerate(words) if w in names}
    assert len(chosen) == len(names)
    order = list(chosen.values())
    assert list(chosen) == names
    body = ["@" if w in chosen else w for w in words]
    text = set(TOKEN.findall(query.lower()))
    anchors = [i for i, w in enumerate(words) if w in text]
    types = [("q" if w in text else ("r" if w[0].isalnum() else w)) for w in body]
    links = []
    for i, w in enumerate(body):
        if w == "@" or not w[0].isalnum() or count[w] < 2 or w in text:
            continue
        dist = min((abs(j - a) for j, x in enumerate(body) if w == x and j != i for a in anchors), default=None)
        if dist is not None:
            links.append((i, dist))
    output = []
    n = len(order)
    for k, i in enumerate(order):
        rank = {
            f"left={min(30, k)}": 1.0,
            f"right={min(30, n - 1 - k)}": 1.0,
            f"fraction={int(10 * k / n)}": 1.0,
            f"cardinality={n}#{k}": 1.0,
            "quantile": (2 * k + 1) / n - 1,
        }
        generic = window(i, types, order, "pattern") | gaps(i, anchors, links)
        unmasked = window(i, words, order, "words") | {"literal=" + words[i]: 1.0}
        output.append((rank, generic, unmasked))
    return names, output


def design(vectors, match):
    c = KINDS.index(match) + 1
    return [{k: v for row in slots[:c] for k, v in row.items()} for slots in vectors]


@lru_cache(None)
def evidence(b, t):
    prompts, answers, source = collect(b, t)
    assert len(prompts) == 1024 and len(set(prompts)) == 1024
    seen = {}
    n = 0
    omitted = 0
    for q, label in answers.items():
        key = (q.history, q.query)
        candidates = pool(Input("", "", *key))
        n += 1
        if label not in candidates:
            omitted += 1
            continue
        rank = candidates.index(label)
        assert seen.setdefault(key, rank) == rank
    return list(seen.items()), dict(evidence=source, feedback=8192, recovered=n, omitted=omitted, usable=len(seen))


def encode(groups, kind, vocab=None):
    frozen = vocab is not None
    if not frozen:
        vocab = {}
    values, indices, ptr = [], [], [0]
    offsets = [0]
    for records in groups:
        for vec in design(records, kind):
            for name, x in vec.items():
                if name not in vocab:
                    if frozen:
                        continue
                    vocab[name] = len(vocab)
                values.append(x)
                indices.append(vocab[name])
            ptr.append(len(values))
        offsets.append(len(ptr) - 1)
    array = sparse.csr_matrix((values, indices, ptr), shape=(len(ptr) - 1, len(vocab)), dtype=float)
    return array, np.array(offsets), vocab


def objective(w, x, offsets, chosen):
    z = x @ w
    width = np.diff(offsets)
    maximum = np.maximum.reduceat(z, offsets[:-1])
    exponents = np.exp(z - np.repeat(maximum, width))
    mass = np.add.reduceat(exponents, offsets[:-1])
    value = np.sum(maximum + np.log(mass) - z[chosen]) + 0.5 * (w @ w)
    weight = exponents / np.repeat(mass, width)
    weight[chosen] -= 1
    return value, x.T @ weight + w


def fit(b, t):
    seen, manifest = evidence(b, t)
    data = [vectorize(*item)[1] for item, _ in seen]
    correct = np.array([i for _, i in seen])
    models = {}
    for kind in KINDS:
        x, offsets, cols = encode(data, kind)
        chosen = correct + offsets[:-1]
        assert (chosen < offsets[1:]).all()
        args = (x, offsets, chosen)
        res = minimize(
            objective,
            np.zeros(len(cols)),
            jac=True,
            method="L-BFGS-B",
            args=args,
            options=dict(ftol=1.0e-13, maxiter=2000, gtol=2.0e-7),
        )
        loss, grad = objective(res.x, *args)
        residual = float(np.max(np.abs(grad)))
        assert res.success and residual < 0.0005, (kind, res.message, residual)
        models[kind] = dict(
            loss=float(loss),
            gradient=residual,
            steps=int(res.nit),
            features=len(cols),
            beta={k: float(res.x[i]) for k, i in cols.items()},
        )
    return dict(size=b, seed=t, manifest=manifest, models=models)


def predict(fits, h):
    choices, values = vectorize(h.history, h.query)
    outputs = [{"first": choices[0], "last": choices[-1]} for _ in fits]
    for kind in KINDS:
        arrays = design(values, kind)
        for item, result in zip(fits, outputs, strict=True):
            w = item["models"][kind]["beta"]
            logits = [math.fsum(w.get(k, 0.0) * v for k, v in x.items()) for x in arrays]
            result[kind] = choices[max(range(len(logits)), key=logits.__getitem__)]
    return outputs


def verify():
    rng = np.random.default_rng(27)
    x = sparse.csr_matrix(rng.normal(size=(14, 7)))
    ix = np.array([0, 2, 5, 10, 14])
    sel = np.array([1, 3, 6, 11])
    for _ in range(50):
        w = rng.normal(size=x.shape[1])
        d = rng.normal(size=x.shape[1])
        _, g = objective(w, x, ix, sel)
        slope = sum(s * objective(w + s * 1e-6 * d, x, ix, sel)[0] for s in (-1, 1)) / 2e-6
        assert abs(slope - g @ d) < 1.0e-6
    # The two blinded models are functions of visible positions, not their word identities.
    docs, _ = evidence(4, 27)
    checks = 0
    for text, _ in docs[::4]:
        a = Input("", "", *text)
        labels, features = vectorize(*text)
        for i in {1, len(labels) // 2, len(labels) - 1}:
            b = a.swap(labels[0], labels[i])
            after, changed = vectorize(b.history, b.query)
            assert after[i] == labels[0] and after[0] == labels[i]
            assert design(features, "pattern") == design(changed, "pattern")
            checks += 1
    print("Finite differences 50, permutation checks", checks)


if __name__ == "__main__":
    verify()
