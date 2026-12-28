"""Coverage of candidate spellings *at reading time*.

Only the visible inventory and a question enter domain(). In particular
the stored lists contain no maps. This study charges K extra int32s to
readers that also expose a copy of the original inventory at query time.
"""

import re
import unicodedata

from . import relation_lookup as lookup
from . import relation_store as store
from . import retention as r


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def domain(text, question):
    """If the header cannot be resolved, leave the alphabet unrestricted across roles."""
    key = lookup.terms(lookup.stem(question))
    fields = store.inventory_groups(text)
    all_values = tuple(sorted({x for f in fields for x in f.choices}))
    assert all_values
    weight = [len(lookup.terms(group.title) & key) for group in fields]
    best = max(weight)
    hits = [f for f, n in zip(fields, weight, strict=True) if n == best and best > 0]
    narrow = tuple(sorted(set(hits[0].choices))) if len(hits) == 1 else all_values
    assert set(narrow) <= set(all_values) and narrow
    return all_values, narrow


def mentions(text, values):
    s = normalize(text)
    return any(re.search(r"(?<![a-z0-9])" + re.escape(normalize(x)) + r"(?![a-z0-9])", s) for x in values)


def render(pair, q):
    rb, nr = r.native().rb, r.native().nr
    if "memory_text" in pair:
        return nr.READER.format(question=q["question"])
    base = rb.base_config()
    if q["relation"] in rb.ROLES:
        return rb.query_text(q, "R0", base)
    assert pair["scenario"] == "multi_role16"
    return rb.READERS["R0"].format(stem=q["question"].removesuffix(" " + base["question_suffix"]))


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def coverage(part, tokenizer):
    """Audit answer inclusion only after setting a domain from visible symbols."""
    from collections import Counter

    import numpy as np

    from .freeze import hashof

    rows = r.rows(part)
    trace = []
    stats = Counter()
    lens = []
    for pair in rows:
        memory = r.inventory(pair, r.native().rb)
        saved = tokenizer.encode(memory, add_special_tokens=False)
        assert decode(tokenizer, saved) == memory and max(saved) < 2**31
        for h in r.BRANCHES:
            stats.update(histories=1, bytes=4 * len(saved))
            for query in pair[h]["questions"]:
                prompt = render(pair, query)
                large, small = domain(memory, prompt)
                gold = normalize(query["gold"])
                lens.extend(len(tokenizer.encode(z, add_special_tokens=False)) for z in large)
                outside = gold not in {normalize(s) for s in small}
                stats.update(
                    n=1,
                    narrowed=int(large != small),
                    joint=len(large),
                    selected=len(small),
                    outside=int(outside),
                    absent=int(gold not in {normalize(s) for s in large}),
                )
                trace.append((hashof(saved), prompt, large, small))
    assert max(lens) <= 16 and min(lens) > 0
    out = dict(**stats, max_tokens=max(lens), avg_tokens=float(np.mean(lens)), stamp=hashof(trace))
    print(part, out, flush=True)
    return out


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from .sample import model

    tok = AutoTokenizer.from_pretrained(model(4), local_files_only=True)
    for s in ("dev", "B", "nat"):
        coverage(s, tok)
