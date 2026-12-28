"""Read a masked query, then try interchanging two self-proposed answers.

Only the history and masked query are used to propose candidates. The model
scores word token sequences, with no EOS or boundary likelihood. A prefix
score bounds all longer token sequences beginning with that prefix.
"""

import itertools
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

from .assessment import adapter
from .response_study import device
from .sample import OUT, model
from .task import user
from .transfer import observed, quoted

ROOT = OUT / "transpose"
VIEWS = ("word", "copy", "stem")
TOKEN = re.compile(r"\b[A-Za-z0-9]+\b")


@dataclass(frozen=True)
class Input:
    life: str
    style: str
    history: str
    query: str

    def candidates(self):
        blacklist = {s.lower() for s in TOKEN.findall(self.query)}
        # Keep only the first occurrence of the same spelling. The order
        # breaks exact ties, without referring to the proposed answer.
        return list(dict.fromkeys(w for r in TOKEN.finditer(self.history) if (w := r.group().lower()) not in blacklist))

    def swap(self, a, b):
        assert a != b and {a, b} <= set(self.candidates())
        table = {a: b, b: a}

        def sub(m):
            token = m.group()
            if token.lower() not in table:
                return token
            out = table[token.lower()]
            return out.capitalize() if token[:1].isupper() else out

        return replace(self, history=TOKEN.sub(sub, self.history))


def visible(row, condition):
    q, _ = (quoted if condition in ("dialogue", "prose") else observed)(row["turn"])
    assert q.count("___") == 1
    return Input(*(row[k] for k in ("life", "style", "history")), query=q)


def prompt(tok, text, view):
    prefix = text.query.partition("___")[0].rstrip()
    stem = {"word": "", "copy": prefix, "stem": "The missing word is"}[view]
    raw = user(asdict(text) | dict(turn=""), "recall")
    assert text.query in raw
    body = tok.apply_chat_template(
        [dict(role="user", content=raw)], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return tok.encode(body + stem, add_special_tokens=False), bool(stem)


def ordered(x, score):
    a, b = list(x)[:2]
    return (a, b) if score[a] >= score[b] else (b, a)


def combine(pair, actual, other):
    """A deterministic tie picks the earlier occurrence in the original text."""
    a, b = pair
    gap = actual[a] - actual[b]
    changed = other[b] - other[a]
    first, _second = ordered(pair, actual)
    return dict(
        words=pair,
        observed=actual,
        intervention=other,
        plain=first,
        transposed=a if gap + changed >= 0.0 else b,
        switches=int((gap >= 0.0) == (changed >= 0.0)),
        margin=(gap + changed) / 2,
    )


class Reader:
    def __init__(self, b, tag=None, batch=48):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.placement = device(b)
        torch.manual_seed(27)
        self.b = b
        self.tok = AutoTokenizer.from_pretrained(model(b))
        self.batch = batch
        self.encode = lru_cache(16384)(self.encode)
        base = AutoModelForCausalLM.from_pretrained(
            model(b), dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True
        )
        self.lm = base
        self.label = f"frozen-{b}"
        self.cost = Counter()
        if tag:
            self.set_weights(tag)
        self.lm.eval()

    def set_weights(self, tag):
        from peft import PeftModel

        assert not tag.startswith("frozen") and f"-{self.b}-" in tag
        if isinstance(self.lm, PeftModel):
            if tag not in self.lm.peft_config:
                self.lm.load_adapter(str(adapter(tag)), adapter_name=tag, is_trainable=False)
            self.lm.set_adapter(tag)
        else:
            self.lm = PeftModel.from_pretrained(self.lm, str(adapter(tag)), adapter_name=tag, is_trainable=False)
        self.lm.eval()
        self.lm.requires_grad_(False)
        self.label = tag

    def encode(self, w, space):
        ids = tuple(self.tok.encode((" " if space else "") + w, add_special_tokens=False))
        assert self.tok.decode(list(ids)).strip() == w and 1 <= len(ids) <= 24
        return ids

    def logps(self, texts, targets):
        """Score the requested continuation tokens using an untruncated vocabulary."""
        import torch

        assert len(texts) == len(targets) > 0

        # Keep the tensor shape fixed for a given sequence length. In BF16
        # the numerical result can otherwise depend on unrelated neighbors.
        def bucket(j):
            return 128 * (1 + len(texts[j]) // 128)

        order = sorted(range(len(texts)), key=bucket)
        blocks = []
        for width, group in itertools.groupby(order, key=bucket):
            assert width <= 1024
            group = list(group)
            step = min(self.batch, max(1, 12288 // width))
            for off in range(0, len(group), step):
                ids = group[off : off + step]
                blocks.append((width, ids + [ids[-1]] * (step - len(ids))))
        result = [None] * len(texts)
        self.cost.update(inputs=len(texts), tokens=sum(map(len, texts)))
        with torch.inference_mode():
            for width, block in blocks:
                n = max(len(targets[j]) for j in block)
                x = [[self.tok.pad_token_id] * (width - len(texts[j])) + list(texts[j]) for j in block]
                z = [list(targets[j]) + [0] * (n - len(targets[j])) for j in block]
                ids = torch.tensor(x, dtype=torch.long, device="cuda")
                mask = ids.ne(self.tok.pad_token_id).long()
                positions = (mask.cumsum(-1) - 1).clamp_min_(0)
                logits = self.lm(
                    input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False, logits_to_keep=1
                ).logits[:, 0, :]
                assert logits.shape[0] == len(block)
                indices = torch.tensor(z, device="cuda")
                vals = logits.float().log_softmax(-1).gather(1, indices).tolist()
                for j, values in zip(block, vals, strict=True):
                    result[j] = dict(zip(targets[j], values[: len(targets[j])], strict=True))
                    assert all(math.isfinite(v) and v <= 0.0 for v in result[j].values())
                self.cost.update(batches=1, padded=len(block) * width)
        assert all(z is not None for z in result)
        return result


def best_two(engine, docs, view, pairs=None, all_words=False):
    """Branch and bound. Terminate only after the two best complete word scores are known."""
    columns = []
    for j, t in enumerate(docs):
        ids, space = prompt(engine.tok, t, view)
        terms = t.candidates() if pairs is None else pairs[j]
        assert len(terms) >= 2 and len(set(terms)) == len(terms)
        words = {w: engine.encode(w, space) for w in terms}
        columns.append(dict(prompt=ids, paths=words, done={}, open={(): 0.0}))
    step = 0
    while True:
        active = []
        for k, col in enumerate(columns):
            paths = col["paths"]
            completed = col["done"]
            cutoff = (
                sorted(completed.values(), reverse=True)[1] if len(completed) >= 2 and not all_words else -float("inf")
            )
            for prefix, acc in col["open"].items():
                if acc < cutoff:
                    continue
                group = [(w, path) for w, path in paths.items() if path[:step] == prefix and len(path) > step]
                opts = tuple(sorted({path[step] for _, path in group}))
                assert len(prefix) == step and opts
                active.append((k, prefix, acc, opts, group))
            col["open"] = {}
        if not active:
            break
        scores = engine.logps([columns[k]["prompt"] + list(pref) for k, pref, *_ in active], [z[3] for z in active])
        for (k, _prefix, acc, _opts, group), values in zip(active, scores, strict=True):
            col = columns[k]
            for word, path in group:
                val = acc + values[path[step]]
                if len(path) == step + 1:
                    col["done"][word] = val
                else:
                    col["open"][path[: step + 1]] = val
        step += 1
        assert step <= 24
    result = []
    for col in columns:
        scored = col["done"]
        assert len(scored) >= 2
        if all_words:
            assert len(scored) == len(col["paths"])
        names = sorted([w for w in col["paths"] if w in scored], key=lambda w: -scored[w])[:2]
        pair = [w for w in col["paths"] if w in names]
        assert len(pair) == 2
        result.append((pair, {w: scored[w] for w in pair}))
    return result


def read(engine, docs, view):
    assert view in VIEWS
    engine.cost.clear()
    t = time.monotonic()
    observed = best_two(engine, docs, view)
    before = dict(engine.cost) | dict(seconds=time.monotonic() - t)
    pairs = [x[0] for x in observed]
    mirror = [d.swap(*p) for d, p in zip(docs, pairs, strict=True)]
    engine.cost.clear()
    t = time.monotonic()
    alternate = best_two(engine, mirror, view, pairs)
    after = dict(engine.cost) | dict(seconds=time.monotonic() - t)
    st = []
    for (pair, a), (again, b) in zip(observed, alternate, strict=True):
        assert again == pair
        st.append(combine(pair, a, b))
    return dict(actual=before, alternate=after, rows=st)


def grade(rows, st):
    """Scoring has no effect on the word pool or inference."""
    assert len(rows) == 2 * len(st) and len(rows) % 4 == 0
    data = rows[::2]
    by = Counter()
    n = len(data)
    for r, c in zip(data, st, strict=True):
        by.update(found=r["target"] in c["words"], both=set(r["choices"]) == set(c["words"]), switch=c["switches"])
    for k in ("plain", "transposed"):
        ok = [x[k] == r["target"] for x, r in zip(st, data, strict=True)]
        by[k] = sum(ok)
        by[k + "_joint"] = 2 * sum(all(ok[j : j + 2]) for j in range(0, n, 2))
    return {k: round(v / n, 6) for k, v in by.items()}


def check():
    from .results import material
    from .task import cases

    for part, c in [
        ("pilot", "main"),
        ("train", "main"),
        *itertools.product(("dev", "test"), ("main", "dialogue", "prose", "paraphrase")),
    ]:
        rows = cases(part) if part in ("pilot", "train") else material(part, c)
        eligible = 0
        widths = []
        for i in range(0, len(rows), 2):
            r, s = rows[i : i + 2]
            x = visible(r, c)
            assert x == visible(s, c)
            terms = x.candidates()
            assert len(terms) >= 2
            widths.append(len(terms))
            eligible += int(set(r["choices"]) <= set(terms))
        print(part, c, "candidates", min(widths), sum(widths) / len(widths), max(widths), "both", eligible, len(widths))
    for p, q, z, y in itertools.product(range(3), repeat=4):
        a, b = dict(a=p, b=q), dict(a=z, b=y)
        x = combine(["a", "b"], a, b)
        t = combine(["b", "a"], b, a)
        assert x["transposed"] != t["transposed"] and x["switches"] == t["switches"]


if __name__ == "__main__":
    check()
