"""Exact string lookup from the retained token IDs and a new question.

The question-side function has no route back to the full conversation,
candidate inventory, uncompressed parse, generation flags or benchmark ID.
"""

import argparse
import hashlib
import re
from collections import Counter

from . import relation_store as store
from . import retention as r
from .freeze import commit, hashof

METHODS = ("match", "nearest", "given", "rotate", "unscoped")
ROOT = r.HERE / "lookup"


def terms(s):
    keys = set()
    for x in re.findall(r"\w+", s.casefold()):
        keys.add(x)
        if x.endswith("s"):
            keys.add(x[:-1])
        if x.endswith("es"):
            keys.add(x[:-2])
        if x.endswith("ies"):
            keys.add(x[:-3] + "y")
    return keys


def decode(text):
    """Accept a small table or explicit equations. Reject unpaired lists."""
    lines = text.strip().splitlines()
    if not lines or (" E[" in text and " V[" in text):
        return []
    out = []
    if lines[0].startswith("Name,"):
        header = [t.strip() for t in lines[0].split(",")]
        for line in lines[1:]:
            row = [s.strip() for s in line.split(",")]
            if len(row) != len(header):
                return []
            out.extend((row[0], h, v) for h, v in zip(header[1:], row[1:], strict=True))
        return out
    current = ""
    for row in re.split(r"[\n;]", text):
        if row.endswith(":"):
            current = row[:-1].strip()
            continue
        if "=" in row:
            field, y = row.split("=", 1)
            out.extend((x.strip(), current, y.strip()) for x in field.split(","))
        elif ":" in row:
            # Untitled multi-value lines cannot reliably identify a role.
            # Return all readings and let exact uniqueness decide.
            field, vals = row.split(":", 1)
            out.extend((field.strip(), current, y.strip()) for y in vals.split(","))
        elif len(row.split()) == 2:
            x, y = row.split()
            out.append((x, current, y))
    return out


def read(ids, question, tokenizer):
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    words = terms(question)
    options = []
    for x, title, y in decode(text):
        if not x or not y:
            continue
        if re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", question, re.IGNORECASE):
            overlap = len(terms(title) & words)
            options.append((overlap, y))
    if not options:
        return ""
    best = max(i for i, y in options)
    vals = set(y for i, y in options if i == best)
    return vals.pop() if len(vals) == 1 else ""


def stem(prompt):
    lines = [s.strip() for s in prompt.splitlines() if "?" in s]
    return lines[0] if len(lines) == 1 else prompt


def write(src, memory, tok):
    k = len(tok.encode(memory, add_special_tokens=False))
    states = {}
    trace = {}
    for method in METHODS:
        if method == "unscoped":
            states[method] = states["match"].copy()
            trace[method] = dict(trace["match"])
            continue
        ids, style, links = store.serialize(src, memory, tok, method)
        assert 0 < len(ids) <= k
        states[method] = list(ids)
        trace[method] = dict(length=len(ids), style=style, ids=hashof(ids), links=hashof([vars(t) for t in links]))
    return states, dict(budget=k, methods=trace)


def evaluate(pair, tok):
    rb, nr = r.native().rb, r.native().nr
    base = rb.base_config()
    mem = r.inventory(pair, rb)
    results = {}
    for h in r.BRANCHES:
        row = pair[h]
        states, trace = write(row["history_text"], mem, tok)
        tests = []
        for q in row["questions"]:
            natural = "memory_text" in pair
            if natural:
                prompt = nr.READER.format(question=q["question"])
            elif q["relation"] in rb.ROLES:
                prompt = rb.query_text(q, "R0", base)
            else:
                assert pair["scenario"] == "multi_role16"
                prompt = rb.READERS["R0"].format(stem=q["question"].removesuffix(" " + base["question_suffix"]))
            hits = {}
            # Score refusals as failures, even for ambiguous lists.
            for m, ids in states.items():
                word = read(ids, prompt if m == "unscoped" else stem(prompt), tok)
                tokens = tok.encode(word, add_special_tokens=False)
                if len(tokens) > rb.ANSWER_CAP:
                    word = ""
                    tokens = []
                out = nr.score(word, q) if natural else rb.scored(dict(answer=word, answer_token_ids=tokens), q, base)
                hits[m] = dict(correct=out["correct"], tokens=tokens, canonical=out["canonical_answer"])
            tests.append(
                dict(
                    uid=q["id"],
                    fact=q["fact_id"],
                    changed=q["intervention_target"],
                    gold=hashlib.sha256(q["gold"].encode()).hexdigest(),
                    methods=hits,
                )
            )
        results[h] = dict(trace=trace, tests=tests)
    return results


def run(split):
    from transformers import AutoTokenizer

    if split == "dev":
        stamp = "dev"
    else:
        from .retention_lock import check

        stamp = check()
    pairs = r.rows(split)
    tok = AutoTokenizer.from_pretrained(r.model(4), local_files_only=True)
    twin = AutoTokenizer.from_pretrained(r.model(8), local_files_only=True)
    assert tok.get_vocab() == twin.get_vocab()
    for b in ("4", "8"):
        r.attest(b)
    versions = dict(script=r.identity(__file__), writer=r.identity(store.__file__), scoring=r.identity(r.__file__))
    result, styles = {}, Counter()
    for j, p in enumerate(pairs):
        out = evaluate(p, tok)
        counts = r.joint(out, METHODS)
        memory = r.inventory(p, r.native().rb)
        assert tok.encode(memory, add_special_tokens=False) == twin.encode(memory, add_special_tokens=False)
        for h in r.BRANCHES:
            check, record = write(p[h]["history_text"], memory, twin)
            assert out[h]["trace"] == record
            styles.update([record["methods"]["match"]["style"]])
            for ids in check.values():
                assert tok.decode(ids) == twin.decode(ids)
        result[str(j)] = dict(pair=hashof(p), result=out, joint=counts)
    job = dict(stamp=stamp, assets=r.verify(), versions=versions, split=split, pairs=result)
    key = hashof(job)
    commit(ROOT / split / f"{key}.json", job)
    print(split, key, dict(styles), flush=True)
    for method in METHODS:
        stats = [v["joint"][method] for v in result.values()]
        print(
            method,
            [
                (field, sum(sum(a[field]) for a in stats), sum(len(a[field]) for a in stats))
                for field in ("changed", "unchanged")
            ],
        )
        unknown = sum(
            not item["methods"][method]["tokens"]
            for v in result.values()
            for h in r.BRANCHES
            for item in v["result"][h]["tests"]
        )
        print("refused", unknown)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=r.FILES)
    run(p.parse_args().split)
