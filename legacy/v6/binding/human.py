"""Prepare local independent readings. Never create simulated human scores."""

import argparse
import json
from collections import Counter, defaultdict

from .ballot import check, digest, generate, item
from .blind import layout, output
from .freeze import hashof
from .sample import OUT, seed
from .task import cases
from .transfer import observed

ROOT = OUT / "human"


def question_rows(part):
    if part in ("dev", "test"):
        d = json.loads(output(part, "sources").read_bytes())
        for row in d["private"]:
            if row["flip"] == 0:
                text = d["questions"][row["qid"]]
                assert hashof(text) == row["qid"]
                yield text, row
    # Model readers see the main story plus the independent prose material.
    # People can also inspect alternate note conventions and the training set.
    for para in (False,) if part == "train" else (True,):
        for j, r in enumerate(cases(part, paraphrase=para)[::2]):
            q, _ = observed(r["turn"])
            order = seed("blind grammar", r["group"]) % 2
            options = r["choices"][:: 1 - 2 * order]
            text = layout("read", [("Account", r["history"]), ("Statement", q)], options)
            y = "AB"[options.index(r["target"])]
            assert item(text)["options"][y] == r["target"]
            meta = dict(
                condition="paraphrase" if para else "main",
                answer=y,
                rubric="read",
                qid=hashof(text),
                group=r["group"],
                source=r["source"],
                h=j % 2,
                rel=r["rel"],
            )
            yield text, meta


def reply_rows(part):
    """Use one reply per relation, reader criterion, trial, size and policy.

    All policies and sizes share the same episode, cell and decoding index.
    Choose identities without using the reply, the grader or an outcome.
    """
    d = json.loads(output(part, "answers").read_bytes())
    units = defaultdict(list)
    for r in d["private"]:
        units[r["b"], r["method"], r["trial"], r["rubric"], r["rel"]].append(r)
    registered = {}
    for (_b, _method, t, _role, rel), lst in sorted(units.items()):

        def key(r, t=t):
            return digest(["independent panel", part, t, r["condition"], r["group"], r["cell"]])

        row = min(lst, key=key)
        k = (t, row["condition"], rel)
        slot = (row["group"], row["cell"], row["draw"])
        assert registered.setdefault(k, slot) == slot
        text = d["questions"][row["qid"]]
        assert hashof(text) == row["qid"]
        yield text, row


def pack(part, stage):
    assert stage == "sources" or part != "train"
    label = f"verify-{part}-{stage}"
    questions = {}
    mapping = []
    for text, row in (question_rows if stage == "sources" else reply_rows)(part):
        q = row["qid"]
        assert questions.setdefault(q, text) == text
        mapping.append(row)
    print("linked", Counter(x["rubric"] for x in mapping))
    if stage == "answers":
        assert all(v == 4 for v in Counter((x["b"], x["method"], x["rubric"], x["trial"]) for x in mapping).values())
    return generate(ROOT, label, questions, mapping)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("train", "dev", "test"))
    cli.add_argument("stage", choices=("sources", "answers"))
    cli.add_argument("--intake", action="store_true")
    a = cli.parse_args()
    if a.intake:
        check(ROOT, f"verify-{a.part}-{a.stage}")
    else:
        pack(a.part, a.stage)
