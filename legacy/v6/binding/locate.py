"""Locate one answer token using public positions. No access to a disputed pair or claim.

The serialized test extension is separate from the immutable generation study.
The two list orders and the two in-line code assignments can be decoded independently.
"""

import argparse
import itertools
import math
import os
import string
import time
from collections import Counter
from dataclasses import asdict

from .assessment import identity
from .freeze import OUT, SIZES, attest, commit, design, hashof, load, validate
from .involution import TOKEN
from .sample import model
from .transpose import CONDITIONS, inputs

ROOT = OUT / "located"
CODES = list(string.ascii_uppercase) + ["A" + k for k in string.ascii_uppercase]
ORDER = ("inline", "list")
READINGS = ("inline+", "inline-", "list+", "list-")
WRAPS = ("prose", "dialogue", "main", "paraphrase")
B = 8
THREADS = 10
WINDOW = 1024
INTRO = (
    "Read the speaker's account and complete the interviewer's sentence. "
    "Use the speaker's final version, including corrections. "
    "A proposed or discarded detail does not count as a fact. "
    "The word for the blank ___ is in the account."
)
ASK = "Reply with only the uppercase code of the word that belongs in the blank."


def pool(doc):
    counts = Counter(s.lower() for s in TOKEN.findall(doc.history))
    words = [x for x in doc.candidates() if counts[x] == 1]
    if not 2 <= len(words) <= len(CODES):
        raise ValueError("out of scope for the exact-once diagnostic")
    return words


def question(doc, reading):
    assert reading in READINGS and doc.query.count("___") == 1
    options = pool(doc)
    arr = CODES[: len(options)]
    if reading.endswith("-"):
        arr = arr[::-1]
    keys = dict(zip(options, arr, strict=True))
    if reading.startswith("inline"):

        def decorate(mt):
            x = mt.group()
            code = keys.get(x.lower())
            return x if code is None else x + "[" + code + "]"

        detail = "A code in brackets follows each eligible word."
        body = TOKEN.sub(decorate, doc.history)
        tail = ""
    else:
        pairs = sorted(zip(arr, options, strict=True), key=lambda z: CODES.index(z[0]))
        detail = "The list gives a code for each eligible word."
        body = doc.history
        tail = "\nCodes: " + " ".join("[" + k + "] " + s for k, s in pairs)
    request = f"{INTRO} {detail}\n\nAccount:\n{body}\n\nSentence:\n{doc.query}{tail}\n\n{ASK}"
    return request, arr


def decision(scores, options):
    assert set(scores) == set(READINGS) and len(set(options)) == len(options)
    values = {}
    for k, x in scores.items():
        assert len(x) == len(options) and all(math.isfinite(v) for v in x)
        values[k] = list(x)
    for tag in ORDER:
        values[tag] = [a + b for a, b in zip(values[tag + "+"], values[tag + "-"], strict=True)]
    values["both"] = [a + b for a, b in zip(values["list"], values["inline"], strict=True)]
    return {k: options[max(range(len(options)), key=x.__getitem__)] for k, x in values.items()}


def scope():
    names = ("locate", "involution", "transpose", "results", "transfer", "task", "assessment")
    return dict(
        files={f: identity(f"binding/{f}.py") for f in names},
        agenda=hashof(design()),
        readings=list(READINGS),
        tags=CODES,
        note="after registered main sampling began, before this extension's own test",
        candidates="once in the history, absent from the masked query",
        backend="transformers CPU SDPA bfloat16",
        sizes=list(SIZES),
        conditions=list(WRAPS),
        pad=64,
        window=WINDOW,
        batch=B,
        threads=THREADS,
        leading="both",
        contrasts=["inline", "list", "inline+", "list+"],
        models={str(b): identity(str(attest(str(b)))) for b in SIZES},
    )


def locked():
    data = load(ROOT / "plan.json")
    assert data == scope()
    return hashof(data)


def file(b, part, condition, tag):
    assert condition in CONDITIONS and tag in READINGS and part in ("dev", "test")
    return ROOT / part / str(b) / condition / (tag + ".json")


def queries(part, condition, tag):
    _, docs = inputs(part, condition)
    items = [question(doc, tag) for doc in docs]
    assert len(items) == len(docs) > 0
    return list(map(asdict, docs)), items


def fingerprint(b, part, condition, tag, docs, items):
    return dict(
        code=locked(), size=b, part=part, condition=condition, tag=tag, queries=hashof(items), public=hashof(docs)
    )


def consume(engine, tok, torch, items):
    code_ids = {s: tok.encode(s, add_special_tokens=False) for s in CODES}
    assert all(len(v) == 1 and tok.decode(v) == k for k, v in code_ids.items())

    def encode(prompt):
        chat = tok.apply_chat_template(
            [dict(role="user", content=prompt)], add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        return tok.encode(chat, add_special_tokens=False)

    payload = [encode(x) for x, _ in items]
    widths = [((len(v) + 63) // 64) * 64 for v in payload]
    assert all(0 < w <= WINDOW for w in widths)
    indices = [code_ids[c][0] for c in CODES]
    rows, waits = [None] * len(items), []
    billed = 0
    with torch.inference_mode():
        for width, block in itertools.groupby(
            sorted(range(len(items)), key=widths.__getitem__), key=widths.__getitem__
        ):
            ix = list(block)
            for j in range(0, len(ix), B):
                start = time.monotonic()
                active = ix[j : j + B]
                batch = active + [active[-1]] * (B - len(active))
                words = [[tok.pad_token_id] * (width - len(payload[i])) + payload[i] for i in batch]
                enc = torch.tensor(words, dtype=torch.long)
                mask = enc.ne(tok.pad_token_id).long()
                pos = (mask.cumsum(-1) - 1).clamp_min_(0)
                logits = (
                    engine(input_ids=enc, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
                    .logits[:, 0, indices]
                    .float()
                    .tolist()
                )
                for i, z in zip(active, logits[: len(active)], strict=True):
                    arr = items[i][1]
                    rows[i] = [z[CODES.index(c)] for c in arr]
                waits.append(time.monotonic() - start)
                billed += B * width
                if len(waits) % 20 == 0:
                    print(
                        "batch",
                        len(waits),
                        sum(x is not None for x in rows),
                        len(rows),
                        round(sum(waits), 2),
                        flush=True,
                    )
    assert all(len(x) == len(q[1]) and all(math.isfinite(v) for v in x) for x, q in zip(rows, items, strict=True))
    return dict(rows=rows, seconds=waits, padded=billed, tokens=list(map(len, payload)))


def run(b, parts, conditions):
    assert set(WRAPS) == set(CONDITIONS)
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert not torch.cuda.is_available()
    torch.set_num_threads(THREADS)
    torch.manual_seed(27)
    tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
    instance = None
    print("plan", locked(), b, flush=True)
    for part in parts:
        if part == "test":
            validate(b, "core")
        for c in conditions:
            for tag in READINGS:
                path = file(b, part, c, tag)
                docs, items = queries(part, c, tag)
                stamp = fingerprint(b, part, c, tag, docs, items)
                if path.exists():
                    assert load(path)["meta"] == stamp
                    continue
                if instance is None:
                    instance = AutoModelForCausalLM.from_pretrained(
                        model(b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                    ).eval()
                    assert all(t.device.type == "cpu" for t in instance.parameters())
                print("start", part, b, c, tag, flush=True)
                read = consume(instance, tok, torch, items)
                commit(path, dict(meta=stamp, **read))
                print("saved", part, b, c, tag, len(items), round(sum(read["seconds"]), 2), flush=True)


def selftest():
    for c in WRAPS:
        _, docs = inputs("dev", c)
        for d in docs:
            words = pool(d)
            assert len(words) == len(set(words))
            for view in ORDER:
                q, s = question(d, view + "+")
                r, t = question(d, view + "-")
                assert s == t[::-1] and q != r
            fake = {k: [float(j == 2) for j in range(len(words))] for k in READINGS}
            assert set(decision(fake, words).values()) == {words[2]}
    print("Passed all development input checks.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("check", "register", "collect"))
    ap.add_argument("--size", type=int, choices=SIZES)
    ap.add_argument("--parts", nargs="+", choices=("dev", "test"), default=("dev",))
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=WRAPS)
    a = ap.parse_args()
    if a.action in ("check", "register"):
        selftest()
        if a.action == "register":
            if not (ROOT / "plan.json").exists():
                assert not list(ROOT.glob("*/*/*/*.json"))
            commit(ROOT / "plan.json", scope())
            print(locked())
    else:
        assert a.size is not None
        run(a.size, a.parts, a.conditions)
