"""Repair a frozen response only if no admissible value was mentioned.

Model input is a view of the retained cache and a question, with a separate
list of admissible strings computed from the original unpaired inventory.
No hidden assignment, evaluator hint or neighboring history is accessible.
"""

import time

from . import entry_domain as vocab
from . import retention as data


def prefixes(answers, stop):
    out = {}
    for row in answers:
        assert 0 < len(row) <= 16 and not set(row) & set(stop)
        for j in range(len(row)):
            out.setdefault(row[:j], set()).add(row[j])
        out.setdefault(row, set()).update(stop)
    assert () in out
    return {k: tuple(sorted(v)) for k, v in out.items()}


def walk(answers, stop, choose):
    tree = prefixes(answers, stop)
    seq = ()
    visits = []
    while True:
        if seq in answers and set(tree[seq]) <= set(stop):
            break
        options = tree[seq]
        assert options
        best = options[0]
        if len(options) > 1:
            best = choose(seq, options)
            assert best in options
            visits.append([len(seq), len(options)])
        if best in stop:
            break
        seq += (best,)
    assert seq in answers
    return list(seq), visits


def constrained(be, cache, prompt, labels):
    """Greedy trie decoding, tie order by token ID and no extra instruction."""
    import torch

    ids = be.query_ids(prompt)
    options = tuple(tuple(be.encode(label)) for label in labels)
    assert len(set(options)) == len(labels)
    before = cache.get_seq_length()
    count = 0

    def select(seq, allowed):
        nonlocal count
        # Every branching point uses an independent view of the same cache.
        # This is slightly more prefill than caching intermediate prefixes.
        query = ids + list(seq)
        count += len(query)
        out = be.forward(query, data.native().rb.view(cache), before)
        logits = out.logits[0, -1, list(allowed)]
        assert torch.isfinite(logits).all()
        return allowed[int(logits.argmax())]

    with torch.inference_mode():
        result, trace = walk(options, tuple(be.stop_ids()), select)
    assert cache.get_seq_length() == before
    assert vocab.decode(be.tokenizer, result) in labels
    return dict(tokens=result, nodes=trace, work=count, eligible=len(labels))


def request(tokenizer, saved, prompt, previous):
    inventory = vocab.decode(tokenizer, saved)
    wide, narrow = vocab.domain(inventory, prompt)
    raw = vocab.decode(tokenizer, previous)
    return {key: choices for key, choices in (("any", wide), ("field", narrow)) if not vocab.mentions(raw, choices)}


def repair(be, states, saved, prompt, initial):
    outputs = {}
    for m, previous in initial.items():
        todo = request(be.tokenizer, saved, prompt, previous)
        if todo:
            assert states is not None
        for key in ("any", "field"):
            if key not in todo:
                new = dict(tokens=previous, nodes=[], work=0, eligible=0, seconds=0.0)
            else:
                then = time.perf_counter()
                new = constrained(be, states[m], prompt, todo[key])
                new["seconds"] = time.perf_counter() - then
            outputs[m + "-" + key] = new
    return outputs


def test():
    import numpy as np

    rng = np.random.default_rng(4801)
    stop = (0, 1)
    for trial in range(500):
        n = 1 + int(rng.integers(16))
        answers = {tuple(rng.integers(2, 8, size=int(rng.integers(1, 6))).tolist()) for _ in range(n)}
        scores = rng.normal(size=(6, 8))
        if trial % 5 == 0:
            scores.fill(1.0)

        def choose(seq, opts, scores=scores):
            return opts[np.argmax(scores[len(seq), list(opts)])]

        x, _ = walk(answers, stop, choose)
        # An independent feasible-prefix scan, without the trie.
        y = ()
        while True:
            allowed = set()
            for r in answers:
                if r[: len(y)] != y:
                    continue
                if y == r:
                    allowed.update(stop)
                else:
                    allowed.add(r[len(y)])
            a = choose(y, tuple(sorted(allowed)))
            if a in stop:
                break
            y += (a,)
        assert tuple(x) == y
    assert vocab.mentions("The correct value is Gail.", ("Gail",))
    assert not vocab.mentions("1380", ("38",))
    print("Checked 500 candidate tries, including prefixes and ties.")


if __name__ == "__main__":
    test()
