"""Read frozen query-key products for every word of one masked account.

We tap normalized pre-rotation queries/keys without altering a forward pass.
Each input is rendered twice, with its question and a neutral cloze. Their
prefixes through all candidate words agree. We never pass a proposed word or
an episode identifier to the reader.
"""

import argparse
import itertools
import os
import time
from collections import Counter
from dataclasses import asdict, replace

import numpy as np

from .assessment import identity
from .freeze import attest, commit, hashof, load
from .involution import TOKEN, prompt, visible
from .response_study import device
from .sample import OUT, model
from .task import cases, user
from .transpose import CONDITIONS, inputs

ROOT = OUT / "key-probes"
BLANK = "you mentioned ___"
LENGTH = 512
FORMAT = dict(
    neutral=BLANK,
    forms=["requested", "neutral"],
    position=["raw", "rotated"],
    tokens=["first", "last", "after"],
    layers=36,
    heads=32,
)
PARTS = ("train", "dev", "test")
SIZES = (4, 8)


def core():
    return dict(
        format=FORMAT,
        code={
            n: identity(f"binding/{n}.py")
            for n in ("qk_read", "involution", "transpose", "task", "transfer", "results", "response_study", "sample")
        },
    )


def documents(part, c):
    if part == "train":
        assert c == "main"
        rows = cases(part)
        docs = [visible(x, c) for x in rows[::2]]
        assert docs == [visible(x, c) for x in rows[1::2]]
        assert len(docs) == 512
        return docs
    return inputs(part, c)[1]


def encoding(tok, doc):
    """Link surface forms to the tokenizer's offsets without knowing the answer."""
    names = doc.candidates()
    assert names and doc.query.count("___") == 1
    where = []
    for variant in (doc, replace(doc, query=BLANK)):
        raw = user(asdict(variant) | dict(turn=""), "recall")
        body = tok.apply_chat_template(
            [dict(role="user", content=raw)], add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        prefix = "\nYour account: "
        assert body.count(prefix) == 1
        zero = body.index(prefix) + len(prefix)
        assert body[zero:].startswith(doc.history + "\n")
        enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc.input_ids, enc.offset_mapping
        assert ids == prompt(tok, variant, "word")[0] and len(ids) <= LENGTH
        loc = {}
        for m in TOKEN.finditer(doc.history):
            key = m[0].lower()
            if key not in names or key in loc:
                continue
            a, b = m.start() + zero, m.end() + zero
            links = [i for i, (left, right) in enumerate(offsets) if right > a and left < b and left < right]
            head, tail = links[0], links[-1]
            assert offsets[head][0] <= a < b <= offsets[tail][1] and tail + 1 < len(ids) - 1
            loc[key] = (head, tail, tail + 1)
        assert list(loc) == names
        where.append((ids, list(loc.values())))
    (a, x), (b, y) = where
    last = max(z[-1] for z in x)
    assert x == y and a[: last + 1] == b[: last + 1] and a != b
    return where


def meta(b, backend, part, c, docs):
    path = attest(str(b))
    return dict(
        model=identity(str(path)),
        size=b,
        backend=backend,
        spec=core(),
        part=part,
        condition=c,
        inputs=hashof([asdict(d) for d in docs]),
        n=len(docs),
        batch=8 if backend == "cpu" else 24,
        width=128,
    )


def paths(b, backend, part, c):
    name = ROOT / backend / str(b) / part / c
    return name.with_suffix(".json"), name.with_suffix(".npy")


class Observer:
    """Store only the final-token query and relevant keys in each head."""

    def __init__(self, b, backend):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.backend = backend
        if backend == "cuda":
            self.hardware = device(b)
        else:
            assert backend == "cpu" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
            self.hardware = dict(pid=os.getpid(), cpu=torch.get_num_threads())
        self.tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            model(b), dtype=torch.bfloat16, device_map={"": backend}, attn_implementation="sdpa", local_files_only=True
        ).eval()
        conf = self.lm.config
        assert (conf.num_hidden_layers, conf.num_attention_heads, conf.num_key_value_heads, conf.head_dim) == (
            36,
            32,
            8,
            128,
        )
        self.layers = self.lm.model.layers
        self.hooks = [self.lm.model.rotary_emb.register_forward_hook(self.rotation)]
        for layer in self.layers:
            self.hooks += [
                layer.self_attn.q_norm.register_forward_hook(self.take_q),
                layer.self_attn.k_norm.register_forward_hook(self.take_k),
            ]
        self.cost = Counter()

    def rotation(self, module, args, out):
        self.cos, self.sin = out

    def take_q(self, module, args, out):
        assert out.size(2) == 32
        self.q = out[:, -1, :, :].contiguous()

    def take_k(self, module, args, out):
        import torch
        from transformers.models.qwen3.modeling_qwen3 import rotate_half

        assert out.size(2) == 8 and self.q is not None
        i, j = self.indices
        q = self.q
        k = out[i, j]
        a = q * self.cos[:, -1, None, :] + rotate_half(q) * self.sin[:, -1, None, :]
        b = k * self.cos[i, j, None, :] + rotate_half(k) * self.sin[i, j, None, :]

        def dot(q1, k1):
            q1 = q1.view(q1.size(0), 8, 4, 128)
            return (q1[i].float() * k1.unsqueeze(2).float()).sum(-1).view(-1, 32) * (128**-0.5)

        self.products.append(torch.stack((dot(q, k), dot(a, b)), dim=1))
        self.q = None

    def run(self, docs, batch):
        import torch

        self.cost.clear()
        seq = [x for doc in docs for x in encoding(self.tok, doc)]
        order = sorted(range(len(seq)), key=lambda j: len(seq[j][0]))
        self.cost.update(inputs=len(seq), tokens=sum(len(x) for x, _ in seq))
        result = [None] * len(seq)
        start = time.monotonic()
        self.replica = None
        with torch.inference_mode():
            for width, g in itertools.groupby(order, key=lambda j: 128 * (len(seq[j][0]) // 128 + 1)):
                group = list(g)
                for s in range(0, len(group), batch):
                    use = group[s : s + batch]
                    ids, loc, count = [], [], []
                    for i, j in enumerate(use + [use[-1]] * (batch - len(use))):
                        vals, tok = seq[j]
                        pad = width - len(vals)
                        count.append(len(tok))
                        ids.append([self.tok.pad_token_id] * pad + vals)
                        loc.extend((i, pad + p) for word in tok for p in word)
                    self.products = []
                    self.q = None
                    self.indices = torch.tensor(loc, device=self.backend, dtype=torch.long).T.contiguous()
                    x = torch.tensor(ids, device=self.backend, dtype=torch.long)
                    mask = x.ne(self.tok.pad_token_id).long()
                    positions = (mask.cumsum(-1) - 1).clamp_min_(0)
                    logits = self.lm(
                        input_ids=x, attention_mask=mask, position_ids=positions, logits_to_keep=1, use_cache=False
                    ).logits[:, 0, :]
                    assert len(self.products) == 36 and torch.isfinite(logits).all()
                    f = torch.stack(self.products, dim=2).reshape(-1, 3, 2, 36, 32).half().cpu().numpy()
                    assert len(f) == sum(count) and np.isfinite(f).all()
                    pointer = 0
                    for i, j in enumerate(use):
                        target = f[pointer : pointer + count[i]]
                        result[j] = target.copy()
                        pointer += count[i]
                    if len(use) < batch:
                        repeat = f[pointer : pointer + count[len(use)]]
                        deviation = float(np.abs(repeat.astype(float) - result[use[-1]]).max())
                        self.replica = max(self.replica or 0, deviation)
                    self.cost.update(batches=1, padded=width * batch)
                    if self.cost["batches"] % 25 == 0:
                        print(
                            "batch",
                            self.cost["batches"],
                            "rows",
                            sum(r is not None for r in result),
                            len(seq),
                            round(time.monotonic() - start, 3),
                            flush=True,
                        )
            self.cost["seconds"] = time.monotonic() - start
        return np.concatenate([np.stack(y, axis=1) for y in zip(result[::2], result[1::2], strict=True)], axis=0)


def inspect(b, backend, part, c, docs):
    receipt, f = paths(b, backend, part, c)
    d = load(receipt)
    assert d["tag"] == meta(b, backend, part, c, docs) and d["sha"] == identity(str(f))
    lengths = [len(x.candidates()) for x in docs]
    assert d["lengths"] == lengths
    store = np.load(f, allow_pickle=False, mmap_mode="r")
    assert store.shape == (sum(lengths), 2, 3, 2, 36, 32) and store.dtype == np.float16
    return store, d


def run(b, backend, parts, conditions):
    engine = None
    for part in parts:
        if part == "test":
            from .qk_study import check

            check()
        for c in conditions if part != "train" else ("main",):
            docs = documents(part, c)
            receipt, f = paths(b, backend, part, c)
            if receipt.exists():
                inspect(b, backend, part, c, docs)
                print("verified", receipt, flush=True)
                continue
            assert not f.exists(), f
            if engine is None:
                engine = Observer(b, backend)
            tag = meta(b, backend, part, c, docs)
            lengths = [len(x.candidates()) for x in docs]
            arr = engine.run(docs, tag["batch"])
            assert arr.shape == (sum(lengths), 2, 3, 2, 36, 32)
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("xb") as out:
                np.save(out, arr, allow_pickle=False)
            d = dict(
                tag=tag,
                sha=identity(str(f)),
                lengths=lengths,
                machine=engine.hardware,
                usage=dict(engine.cost),
                replicate=engine.replica,
            )
            commit(receipt, d)
            print("collected", b, part, c, d["sha"], arr.shape, d["usage"], d["replicate"], flush=True)


def check_input(b):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
    assert tok.is_fast
    for part, c in [("train", "main")] + [("dev", x) for x in CONDITIONS]:
        docs = documents(part, c)
        lengths = [len(s) for d in docs for s, x in encoding(tok, d)]
        print(part, c, len(docs), max(lengths), sum(lengths), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=("check", "cuda", "cpu"))
    p.add_argument("b", type=int, choices=SIZES)
    p.add_argument("--parts", nargs="+", choices=PARTS, default=("train", "dev"))
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    args = p.parse_args()
    if args.backend == "check":
        check_input(args.b)
    else:
        run(args.b, args.backend, args.parts, args.conditions)
