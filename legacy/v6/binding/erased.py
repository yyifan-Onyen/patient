"""What remains if the predicted position must survive any singleton permutation?

This reader sees the slot pattern and word bag but no mapping of singleton
words to slots. Cache keys are complete public requests. It never sees
the other history, even to discover which two words are in question.
"""

import argparse
import itertools
import os

from . import locate as base
from .assessment import identity
from .freeze import commit, hashof, load, validate
from .involution import TOKEN, Input
from .sample import model
from .transpose import inputs

ROOT = base.ROOT / "erased"
VIEWS = ("forward", "reverse")
NOTICE = (
    "Read this speaker's account and locate the position of the word missing from the interviewer's sentence. "
    "Each bracketed code hides one word. The alphabetic list contains those words in no particular role. "
    "Each word belongs to one code. Use the speaker's final version after corrections. "
    "Which code hides the answer to the blank ___?"
)


def representation(doc, view):
    assert view in VIEWS
    words = base.pool(doc)
    codes = base.CODES[: len(words)]
    if view == "reverse":
        codes = codes[::-1]
    mapping = dict(zip(words, codes, strict=True))

    def tag(m):
        title = m.group()
        lower = title.lower()
        return title if lower not in mapping else "[" + mapping[lower] + "]"

    frame = TOKEN.sub(tag, doc.history)
    return (doc.query, frame, tuple(sorted(words))), tuple(codes)


def request(doc, view):
    (q, text, words), codes = representation(doc, view)
    body = f"{NOTICE}\n\nAccount:\n{text}\n\nHidden words: " + ", ".join(words) + f"\n\nSentence:\n{q}\n\n{base.ASK}"
    return body, codes


def example():
    x = Input(
        "speaker", "formal", "I checked the bag on Thursday. Later, I checked the locker.", "you checked the ___ first"
    )
    names = base.pool(x)
    assert 2 <= len(names) <= 6
    for view in VIEWS:
        target = request(x, view)
        for permutation in itertools.permutations(names):
            trans = dict(zip(names, permutation, strict=True))
            y = Input(
                x.life, x.style, TOKEN.sub(lambda t, values=trans: values.get(t[0].lower(), t[0]), x.history), x.query
            )
            assert request(y, view) == target
            assert base.pool(y) == list(permutation)
    print("Verified all permutations on", len(names), "positions.")


def unique(part, c, view):
    _, docs = inputs(part, c)
    queries = [request(d, view) for d in docs]
    cache = {}
    indices = [cache.setdefault(k, len(cache)) for k in queries]
    items = list(cache)
    assert all(items[idx] == q for idx, q in zip(indices, queries, strict=True))
    return items, indices


def plan():
    return dict(
        reader=identity("binding/erased.py"),
        original=base.locked(),
        views=list(VIEWS),
        conditions=list(base.WRAPS),
        sizes=list(base.SIZES),
        focus="compare commitment to position before and after stripping singleton identities",
        scope="secondary perturbation before decoding its own data",
    )


def locked():
    data = load(ROOT / "plan.json")
    assert data == plan()
    return hashof(data)


def stamp(b, part, c, view, items, indices):
    return dict(lock=locked(), size=b, split=part, condition=c, view=view, items=hashof(items), indices=hashof(indices))


def file(b, part, c, view):
    return ROOT / part / str(b) / c / (view + ".json")


def run(b, parts):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert not torch.cuda.is_available()
    print("plan", locked(), b, flush=True)
    torch.set_num_threads(base.THREADS)
    torch.manual_seed(27)
    tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
    instance = None
    for part in parts:
        if part == "test":
            validate(b, "core")
        for c, view in itertools.product(base.WRAPS, VIEWS):
            items, indices = unique(part, c, view)
            meta = stamp(b, part, c, view, items, indices)
            path = file(b, part, c, view)
            if path.exists():
                assert load(path)["meta"] == meta
                continue
            if instance is None:
                instance = AutoModelForCausalLM.from_pretrained(
                    model(b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                ).eval()
                assert all(p.device.type == "cpu" for p in instance.parameters())
            print("start", part, b, c, view, len(items), flush=True)
            read = base.consume(instance, tok, torch, items)
            commit(path, dict(meta=meta, **read))
            print("saved", part, b, c, view, len(items), round(sum(read["seconds"]), 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("register", "collect"))
    ap.add_argument("--b", type=int, choices=base.SIZES)
    ap.add_argument("--parts", nargs="+", choices=("dev", "test"), default=("dev",))
    a = ap.parse_args()
    if a.phase == "register":
        example()
        if not (ROOT / "plan.json").exists():
            assert not list(ROOT.glob("*/*/*/*.json"))
        commit(ROOT / "plan.json", plan())
        print(locked())
    else:
        assert a.b is not None
        run(a.b, a.parts)
