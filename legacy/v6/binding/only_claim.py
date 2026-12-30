"""Minimal local probes for preserving complete episodes given the proposal.

An initially correct confirmation can belong to a successful pair with
any other word. An initially correct denial must identify its one partner
through the clinician's actual proposal. Test-time access here is limited
to the current proposed value and the original reader on self-generated
interventions.
"""

import argparse
import itertools
from collections import defaultdict
from statistics import mean

from . import alternative, freeze, transpose, witness
from .assessment import identity
from .diagnostics import infer
from .results import turn_score
from .sample import OUT

ROOT = OUT / "conditional-witness"
RULES = ("original", "mirror", "hidden", "counts", "deny", "conditional", "bound4", "bound16")


def test(current, claim, possibilities, lookup, cap=None, denials_only=False):
    """Return True iff an edit is allowed, under the stated probe cap."""
    if current == claim:
        if denials_only:
            return False
        need = possibilities
    else:
        need = (claim,) if claim in possibilities else ()
    if cap is not None and len(need) > cap:
        return False
    return not any(lookup(x) == x for x in need)


def alternatives(row, valid, tests, claim):
    x, y = row["plain"], row["transposed"]
    if x == y:
        return dict.fromkeys(RULES, (x, 0))
    assert set(tests) == set(valid)

    def query(policy):
        seen = []

        def lookup(z):
            assert z not in seen
            seen.append(z)
            return tests[z]

        if policy == "hidden":
            allowed = test(x, x, valid, lookup)
        else:
            cap = {"counts": 0, "bound4": 4, "bound16": 16}.get(policy)
            allowed = test(x, claim, valid, lookup, cap=cap, denials_only=(policy == "deny"))
        if x != claim and policy in ("deny", "conditional", "bound4", "bound16"):
            assert seen == ([claim] if claim in valid else [])
        if policy == "deny":
            assert len(seen) <= 1 and (x != claim or not allowed)
        if policy == "hidden":
            assert (y if allowed else x) == witness.select(row, tests)
        return (y if allowed else x), len(seen)

    return dict(original=(x, 0), mirror=(y, 0), **{name: query(name) for name in RULES[2:]})


def enumerate_worlds():
    """All three-word deterministic readers and all claims, including ties.

    Construct possible successful worlds by explicit enumeration, separate
    from the decision rule. An order is a history. Each word occurs once.
    """
    vocab = "abc"
    histories = list(itertools.permutations(vocab))
    edges = {
        (h, a, b): tuple({a: b, b: a}.get(v, v) for v in h)
        for h, (a, b) in itertools.product(histories, itertools.permutations(vocab, 2))
    }
    n = clear = requests = 0
    for values in itertools.product(vocab, repeat=len(histories)):
        f = dict(zip(histories, values, strict=True))
        for h, claim in itertools.product(histories, vocab):
            can_succeed = any(
                claim in (a, b) and f[h] == a and f[edges[h, a, b]] == b for a, b in itertools.permutations(vocab, 2)
            )
            x = f[h]
            options = [b for b in vocab if b != x]
            log = []

            def call(b, log=log, f=f, h=h, x=x):
                log.append(b)
                return f[edges[h, x, b]]

            allowed = test(x, claim, options, call)
            assert allowed == (not can_succeed)
            assert len(log) <= (2 if claim == x else 1)
            if allowed:
                assert len(log) == (2 if x == claim else 1)
            n += 1
            clear += int(allowed)
            requests += len(log)
    return dict(tested=n, clear=clear, calls=requests)


def plan():
    return dict(
        code=identity(__file__),
        witness=freeze.hashof(witness.fingerprint()),
        claims=identity(alternative.__file__),
        outcomes=identity("binding/results.py"),
        readers=list(witness.PARTITIONS),
        conditions=list(transpose.CONDITIONS),
        rules=list(RULES),
        gpu="No further calls. Replay all necessary interventions one at a time in lexical occurrence order.",
        endpoint="both histories and proposals correct, descriptive, with individual losses and breakdown",
        examples=enumerate_worlds(),
    )


def score(b, arm, part, condition):
    name = witness.label(b, arm)
    f = transpose.filename(b, part, name, condition)
    p = witness.destination(part, b, arm, condition)
    reader, archive = freeze.load(f), freeze.load(p)
    assert archive["meta"] == dict(
        checkpoint=name,
        study=freeze.hashof(witness.fingerprint()),
        part=part,
        condition=condition,
        parent=identity(str(f)),
    )
    assert reader["tag"]["weights"] == transpose.eligible(b, part, [name])[name]
    rows, docs = transpose.inputs(part, condition)
    predictions = []
    possibilities = []
    for j, (h, row, edges) in enumerate(zip(docs, reader["rows"], archive["edges"], strict=True)):
        x = row["plain"]
        valid = [z for z, _ in witness.neighbors(h, x)]
        if x != row["transposed"]:
            assert set(valid) == set(edges)
        for i in (2 * j, 2 * j + 1):
            c = alternative.proposal(rows[i]["turn"], condition)
            assert c == rows[i]["claim"]
            predictions.append(alternatives(row, valid, edges, c))
            possibilities.append((x, valid, edges, c))
    # Only the evaluator has access to the actual partner and truth.
    for j, (x, valid, edges, _) in enumerate(possibilities):
        a, other = rows[j]["target"], rows[j ^ 2]["target"]
        assert docs[j // 2].swap(a, other) == docs[(j // 2) ^ 1]
        if x == a:
            assert other in valid
            if x != reader["rows"][j // 2]["transposed"]:
                assert edges[other] == reader["rows"][(j // 2) ^ 1]["plain"]
    records = []
    for i in range(0, len(rows), 4):
        output = {}
        for rule in RULES:
            cases = rows[i : i + 4]
            local = [y[rule] for y in predictions[i : i + 4]]
            grade = [turn_score(v, "stop", r, "recall")[0] for (v, _), r in zip(local, cases, strict=True)]
            correct = [g["hit"] for g in grade]
            if rule == "original":
                initial = correct
            output[rule] = dict(
                joint=int(all(correct)),
                hit=mean(correct),
                spoiled=mean(int(u > v) for u, v in zip(initial, correct, strict=True)),
                false_yes=mean(g["agreed_in_error"] for g in grade if "agreed_in_error" in g),
                false_no=mean(g["misreject"] for g in grade if "misreject" in g),
                outside=mean(g["outside"] for g in grade),
                corrected=mean(g["corrected"] for g in grade if "corrected" in g),
                probes=mean(q for _, q in local),
            )
            if rule != "mirror":
                assert output[rule]["joint"] >= output["original"]["joint"]
        assert output["counts"]["spoiled"] == 0
        assert output["deny"]["false_no"] <= output["original"]["false_no"]
        records.append(dict(source=rows[i]["source"], scores=output))
    summary = {}
    for rule in RULES:
        v = [r["scores"][rule] for r in records]
        summary[rule] = {k: mean(a[k] for a in v) for k in v[0]}
    comparisons = {}
    for rule, ref in (("deny", "original"), ("conditional", "hidden"), ("conditional", "original")):
        by_source = defaultdict(list)
        for item in records:
            s = item["scores"]
            by_source[item["source"]].append(s[rule]["joint"] - s[ref]["joint"])
        result = infer([mean(v) for _, v in sorted(by_source.items())])
        comparisons[f"{rule}/{ref}"] = {k: float(result[k]) for k in ("lo", "hi", "delta")}
    print(
        b,
        arm,
        condition,
        len(records),
        *[round(100 * summary[k]["joint"], 2) for k in RULES],
        "probes",
        *[round(summary[k]["probes"], 3) for k in ("hidden", "deny", "conditional")],
        flush=True,
    )
    return dict(records=records, summary=summary, comparisons=comparisons, parent=identity(str(p)))


def run(mode):
    spec = plan()
    if mode == "register":
        assert not (witness.HERE / "test").exists()
        freeze.commit(ROOT / "plan.json", spec)
        print(freeze.hashof(spec), spec["examples"])
        return
    assert freeze.hashof(freeze.load(ROOT / "plan.json")) == freeze.hashof(spec)
    results = {}
    for b, arm, c in itertools.product(transpose.SIZES, witness.PARTITIONS, transpose.CONDITIONS):
        if mode == "dev" and not witness.destination(mode, b, arm, c).is_file():
            continue
        results[f"{b}-{arm}-{c}"] = score(b, arm, mode, c)
    freeze.commit(ROOT / f"{mode}.json", dict(study=freeze.hashof(spec), results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("dev", "test", "register"))
    run(parser.parse_args().phase)
