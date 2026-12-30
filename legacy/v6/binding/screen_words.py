"""Exact open-word inference on unfiltered narratives, using CPU only.

Resolve the two most likely word prefixes without any reference alternatives.
Then score the most likely *complete* one-word reply. A bound often certifies
the prefix winner after one extra score. Reuse only deterministic public token
queries. Reference-restricted rescoring runs afterwards as an oracle control.
"""

import itertools
import math
import random
import time
from collections import Counter
from functools import lru_cache

from .involution import Reader, best_two, combine, prompt

BATCH = 12
STEP = 32
LIMIT = 512
THREADS = 10


class Frozen:
    def __init__(self, b):
        import os

        assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .sample import model

        assert not torch.cuda.is_available()
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        torch.manual_seed(27)
        self.tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            model(b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).eval()
        assert all(t.device.type == "cpu" for t in self.lm.parameters())
        assert self.tok.eos_token_id == self.lm.config.eos_token_id == 151645
        self.encode = lru_cache(16384)(self.encode)
        self.cache = {}
        self.cost = Counter()

    encode = Reader.encode

    def logps(self, texts, targets):
        """Same padded shape at every occurrence of a request. Memoize per block."""
        import torch

        assert len(texts) == len(targets) > 0
        items = {}
        for seq, options in zip(texts, targets, strict=True):
            assert 0 < len(seq) < LIMIT
            key = tuple(seq)
            wanted = set(options) - self.cache.get(key, {}).keys()
            if wanted:
                items.setdefault(key, set()).update(wanted)
        self.cost.update(requests=len(texts), reads=len(items), tokens=sum(map(len, items)))

        def width(seq):
            return STEP * math.ceil(len(seq) / STEP)

        tic = time.monotonic()
        with torch.inference_mode():
            for w, group in itertools.groupby(sorted(items, key=width), key=width):
                block = list(group)
                for off in range(0, len(block), BATCH):
                    valid = block[off : off + BATCH]
                    batch = valid + [valid[-1]] * (BATCH - len(valid))
                    padded = [[self.tok.pad_token_id] * (w - len(q)) + list(q) for q in batch]
                    x = torch.tensor(padded, dtype=torch.long)
                    mask = x.ne(self.tok.pad_token_id).long()
                    pos = (mask.cumsum(-1) - 1).clamp_min_(0)
                    scores = (
                        self.lm(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
                        .logits[:, 0, :]
                        .float()
                        .log_softmax(-1)
                    )
                    for i, seq in enumerate(valid):
                        ids = sorted(items[seq])
                        col = self.cache.setdefault(seq, {})
                        assert not (set(col) & set(ids))
                        values = scores[i, ids].tolist()
                        assert all(math.isfinite(s) and s <= 0.0 for s in values)
                        col.update(zip(ids, values, strict=True))
                    self.cost.update(batches=1, padded=BATCH * w)
                    if self.cost["batches"] % 50 == 0:
                        print("forward", self.cost["batches"], "padded", self.cost["padded"], flush=True)
        self.cost.update(seconds=time.monotonic() - tic)
        return [{k: self.cache[tuple(q)][k] for k in ids} for q, ids in zip(texts, targets, strict=True)]


def exact(engine, contexts, paths, prefix):
    """Best word ending immediately in EOS, with a strict one-candidate bound."""
    eos = engine.tok.eos_token_id
    n = len(paths)
    assert len(contexts) == len(prefix) == n
    winner = [max(v, key=v.__getitem__) for _, v in prefix]
    best = [{} for _ in range(n)]
    verified = []
    one = engine.logps([q + list(x[a]) for q, x, a in zip(contexts, paths, winner, strict=True)], [(eos,)] * n)
    state = []
    for i, (first, scores) in enumerate(zip(winner, one, strict=True)):
        p = prefix[i][1]
        value = p[first] + scores[eos]
        best[i][first] = value
        proved = value > min(p.values())
        verified.append(proved)
        if not proved:
            others = [w for w in paths[i] if w != first]
            state.append((i, (), 0.0, others))
    while state:
        requests = []
        for i, seq, score, words in state:
            if score < max(best[i].values()):
                continue
            groups = {}
            for w in words:
                path = paths[i][w]
                assert path[: len(seq)] == seq and eos not in path
                k = eos if len(seq) == len(path) else path[len(seq)]
                groups.setdefault(k, []).append(w)
            requests.append((i, seq, score, groups))
        if not requests:
            break
        z = engine.logps(
            [contexts[i] + list(seq) for i, seq, *_ in requests], [tuple(sorted(opt)) for _, _, _, opt in requests]
        )
        state = []
        for (i, seq, score, groups), ve in zip(requests, z, strict=True):
            for token, branch in groups.items():
                new = score + ve[token]
                if token == eos:
                    assert len(branch) == 1
                    best[i][branch[0]] = new
                elif new >= max(best[i].values()):
                    state.append((i, (*seq, token), new, branch))
    out = []
    for i, names in enumerate(paths):
        # Ties are resolved in order of appearance, regardless of search.
        word = max(names, key=lambda w: best[i].get(w, -math.inf))
        out.append(
            dict(
                complete=word,
                certified=verified[i],
                terminal=best[i][word],
                first_complete=best[i][winner[i]],
                full_words=len(best[i]),
            )
        )
    return out


def predict(engine, docs):
    """This function receives no pair of alternatives and no reference answer."""
    engine.cache.clear()
    engine.cost.clear()
    base = best_two(engine, docs, "word")
    original = dict(engine.cost)
    engine.cost.clear()
    enc = [prompt(engine.tok, doc, "word") for doc in docs]
    assert all(not space for _, space in enc)
    paths = [{w: engine.encode(w, False) for w in doc.candidates()} for doc in docs]
    done = exact(engine, [q for q, _ in enc], paths, base)
    termination = dict(engine.cost)
    engine.cost.clear()
    flipped = [d.swap(*pair) for d, (pair, _) in zip(docs, base, strict=True)]
    comparison = best_two(engine, flipped, "word", [p for p, _ in base])
    values = []
    for (pair, a), (other, b), entry in zip(base, comparison, done, strict=True):
        assert pair == other
        original_out = combine(pair, a, b)
        if entry["certified"]:
            assert entry["complete"] == original_out["plain"]
        values.append(original_out | entry)
    return values, dict(prefix=original, end=termination, exchange=dict(engine.cost))


def check():
    """Exercise ties, nested prefixes, a minority of early exits and brute force."""

    class Tokenizer:
        eos_token_id = 0

    class Test:
        tok = Tokenizer()

        def logps(self, texts, targets):
            return [{k: table[tuple(t), k] for k in vals} for t, vals in zip(texts, targets, strict=True)]

    rng = random.Random(419)
    for ties in (False, True):
        ok = Counter()
        for _ in range(100):
            cases, oracle, prefix, targets, table = [], [], [], [], {}
            for x in range(21):
                ctx = [10 + x]
                names = {(1,), (1, 2)}
                for _ in range(rng.randint(0, 12)):
                    names.add(tuple(rng.choice((1, 2, 3, 4)) for k in range(rng.randint(1, 5))))
                pool = {str(t): t for t in sorted(names)}
                scores, final = {}, {}
                for w, seq in pool.items():
                    score = 0.0
                    for j, k in enumerate((*seq, 0)):
                        if j == len(seq):
                            scores[w] = score
                        z = -float(rng.randint(1, 4)) if ties else -rng.random() * 8
                        score += table.setdefault((tuple(ctx) + seq[:j], k), z)
                    final[w] = score
                top = sorted(pool, key=lambda w: -scores[w])[:2]
                args = [w for w in pool if w in top]
                prefix.append((args, {k: scores[k] for k in args}))
                cases.append(ctx)
                targets.append(pool)
                oracle.append((max(final, key=final.__getitem__), max(final.values())))
            for item, gold in zip(exact(Test(), cases, targets, prefix), oracle, strict=True):
                assert (item["complete"], item["terminal"]) == gold
                ok[item["certified"]] += 1
        assert all(ok.values()) and len(ok) == 2
        print("brute-force exact", sum(ok.values()), "ties", ties, ok, flush=True)


if __name__ == "__main__":
    check()
