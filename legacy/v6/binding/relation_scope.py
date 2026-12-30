"""Post hoc stress tests for conjunctive and corrected handovers.

Uses the CC BY 4.0 controlled (not NatRel) input assignments by
Yoon and Lim. Changes are local to this experiment and never enter
official evaluations. The deterministic comparator that interprets the
explicit marker knows this constructed grammar and serves as a sanity check.
"""

from collections import Counter
from itertools import product

from . import relation_lookup as ll
from . import relation_store as rs
from . import retention as r
from . import retention_lock as lock
from .freeze import commit, hashof

KINDS = ("sentence", "blocks")
CHOICES = ("first", "second")
METHODS = ("match", "nearest", "first", "last", "interpret")


def fields(row):
    return {f["entity"]: (f["relation"].split("-")[-1], f["value"]) for f in row["facts"]}


def build(x, y, kind, index):
    """Change a scope word, hold all entities and values in place."""
    assert x.keys() == y.keys()
    if kind == "sentence":
        lines = []
        for subject in x:
            role, a = x[subject]
            other, b = y[subject]
            assert role == other
            if a == b:
                lines.append(f"The {role} of {subject} is {a}.")
            else:
                choice = ("former", "latter")[index]
                lines.append(f"For the {role} of {subject}, I listed {a} and {b} but confirmed the {choice}.")
        return "\n".join(lines)
    assert kind == "blocks"

    def describe(z):
        return "\n".join(f"The {role} of {subject} is {value}." for subject, (role, value) in z.items())

    marker = "I checked, and the " + CHOICES[index] + " report is correct."
    return "\n\n".join((describe(x), describe(y), marker))


def narrow(src, kind, method):
    """Project one visibly marked clause or block. No access to answer fields."""
    if method in ("match", "nearest"):
        return src
    if kind == "blocks":
        a, b, tag = src.split("\n\n")
        idx = {"first": 0, "last": 1, "interpret": int("second report" in tag)}[method]
        return (a, b)[idx]
    result = []
    for line in src.splitlines():
        if ", I listed " not in line:
            result.append(line)
            continue
        prefix, right = line.split(", I listed ")
        forms, tag = right.split(" but confirmed ")
        idx = {"first": 0, "last": 1, "interpret": int("latter" in tag)}[method]
        result.append(prefix + " is " + forms.split(" and ")[idx] + ".")
    return "\n".join(result)


def trial(pair, kind, reverse, tokenizer):
    mem = r.inventory(pair, r.native().rb)
    records = [fields(pair[h]) for h in r.BRANCHES]
    docs = [build(*records[:: (-1 if reverse else 1)], kind, j ^ reverse) for j in range(2)]
    assert docs[0] != docs[1]
    # A direct witness of non-identifiability, before either question.
    for group in rs.inventory_groups(mem):
        assert (rs.costs(docs[0], group) == rs.costs(docs[1], group)).all()
    results = {}
    for arm in METHODS:
        packed = []
        for text in docs:
            ids, style, _ = rs.serialize(
                narrow(text, kind, arm), mem, tokenizer, "nearest" if arm == "nearest" else "match"
            )
            assert style != "unpaired" and len(ids) <= len(tokenizer.encode(mem, add_special_tokens=False))
            packed.append(ids)
        by_case = Counter()
        for a, b in zip(pair["H0"]["questions"], pair["H1"]["questions"], strict=True):
            assert a["id"] == b["id"] and a["question"] == b["question"]
            prompt = ll.stem(r.native().rb.query_text(a, "R0", r.native().rb.base_config()))
            correct = []
            for ids, q in zip(packed, (a, b), strict=True):
                value = ll.read(ids, prompt, tokenizer)
                correct.append(int(value == q["gold"]))
            name = a["intervention_target"]
            by_case[name] += int(all(correct))
            by_case[name + "-correct"] += sum(correct)
        if arm in ("match", "nearest", "first", "last"):
            assert packed[0] == packed[1] and by_case["changed"] == 0
        if arm == "interpret":
            assert by_case["changed"] == by_case["unchanged"] == 2
        results[arm] = dict(by_case)
    return results


def stress():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(r.model(4), local_files_only=True)
    stamp = lock.check()
    outcomes = {}
    for kind in KINDS:
        pairs = r.rows("B")
        tally = {k: Counter() for k in METHODS}
        rows = []
        for pair, rev in product(pairs, (0, 1)):
            result = trial(pair, kind, rev, tok)
            rows.append(result)
            for key, c in result.items():
                tally[key].update(c)
        outcomes[kind] = dict(total={k: dict(v) for k, v in tally.items()}, cases=rows)
        print(kind, len(rows), outcomes[kind]["total"], flush=True)
    doc = dict(code=r.identity(__file__), primary=stamp, seedless=True, results=outcomes)
    key = hashof(doc)
    commit(r.HERE / "scope" / (key + ".json"), doc)
    print(key)


if __name__ == "__main__":
    stress()
