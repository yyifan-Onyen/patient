"""Independent exploratory registration for field order.

This follow-up shares the frozen bases and original corpus, with separate runs.
A held-out analysis is permitted only after both complete training series.
"""

import argparse
from itertools import product
from pathlib import Path

from . import field_task as f
from . import freeze
from .assessment import TRIALS, weights
from .curriculum import build
from .results import material
from .sample import OUT, model
from .task import cases

SIZES = (4, 8)
FILES = (
    "field_register field_task field_train field_eval field_score field_tests response_study "
    "assessment forms results learn curriculum task transfer freeze sample diagnostics"
).split()
PLAN = f.ROOT / "design.json"
FIT = f.ROOT / "trained.json"
INPUT = f.ROOT / "token-check.json"


def design():
    train = cases("train")
    source = [Path("binding") / (k + ".py") for k in FILES] + [Path("binding/field_run.sh")]
    return dict(
        files=freeze.fingerprint(source),
        token_check=freeze.hashof(freeze.load(INPUT)),
        model={str(b): freeze.hashof(freeze.load(freeze.attest(str(b)))) for b in SIZES},
        train=freeze.hashof(train),
        schedule={str(t): freeze.hashof(build(train, "vanilla", t)["schedule"]) for t in TRIALS},
        materials={
            part + "-" + kind: freeze.hashof(material(part, kind))
            for part, kind in (("dev", "main"), ("test", "main"), ("test", "paraphrase"))
        },
        arms=list(f.ARMS),
        seeds=list(TRIALS),
        sizes=list(SIZES),
        exposures=32768,
        steps=128,
        draws=dict(eval=8, train=8),
        decoding="unchanged Supplement",
        before=("After the 4B dev two-field failures. Prior test results known for other training runs."),
        question="Can placing the fact first change joint success at the same schedule and two-field burden?",
        endpoint="Test main joint success. Matched instructions. Fact-first minus verdict-first per size.",
        inference=(
            "Source means over three trial differences, two-sided sign flips "
            "Holm within the two field comparisons, 10000 resamples, all trial differences."
        ),
        diagnostics=(
            "Frozen prompt effect, both mismatches, paraphrase, raw support, "
            "training activity and factorized parser. Retain zero runs and cutoffs."
        ),
        scope=(
            "Exploratory same-corpus follow-up. Training plus deployment instruction and "
            "generation order. No independent claim about psychological process."
        ),
    )


def check():
    plan = design()
    assert freeze.hashof(plan) == freeze.hashof(freeze.load(PLAN))
    return freeze.hashof(plan)


def preflight():
    from transformers import AutoTokenizer

    f.unit()
    outputs = {}
    for b in SIZES:
        freeze.attest(str(b))
        tok = AutoTokenizer.from_pretrained(model(b))
        for part, kind in [("train", "main"), ("dev", "main"), ("test", "main"), ("test", "paraphrase")]:
            rows = cases("train") if part == "train" else material(part, kind)
            ids = []
            for arm in f.ARMS:
                text = [f.prompt(f.public(r), arm) for r in rows]
                assert len(text) == len(rows)
                chat = [
                    tok.apply_chat_template(
                        [dict(role="user", content=p)],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for p in text
                ]
                ids.append(tok(chat, add_special_tokens=False, return_attention_mask=False).input_ids)
            switches = set()
            for x, y in zip(*ids, strict=True):
                i, j = [i for i, (a, z) in enumerate(zip(x, y, strict=True)) if a != z]
                assert j == i + 1 and x[i] == y[j] and x[j] == y[i]
                switches.add((x[i], x[j]))
            assert len(switches) == 1
            peak = max(map(len, ids[0]))
            assert peak + (24 if part == "train" else 32) <= (512 if part == "train" else 1024)
            spec = dict(n=len(rows), peak=peak, swap=list(next(iter(switches))), tokenization=freeze.hashof(ids))
            outputs[f"{b}-{part}-{kind}"] = spec
            print(b, part, kind, spec, flush=True)
    freeze.commit(INPUT, outputs)


def register():
    if not PLAN.exists():
        assert not FIT.exists()
        assert not any((OUT / f.name(b, a, t)).exists() for b, a, t in product(SIZES, f.ARMS, TRIALS))
        assert all(not (f.ROOT / x).exists() for x in ("dev", "test"))
        freeze.commit(PLAN, design())
    return check()


def pin(create=False):
    from . import field_eval as ev
    from .field_score import trajectory

    version = check()
    updates = {}
    support = {}
    for b, a, t in product(SIZES, f.ARMS, TRIALS):
        name = f.name(b, a, t)
        track = trajectory(b, t, a, version)
        support[name] = freeze.hashof(track)
        updates[name] = weights(name)
    dev = {str(j): ev.verify(j, version) for b in SIZES for j in ev.jobs(b, "dev")}
    assert len(updates) == 12 and len(dev) == 36
    summary = dict(registration=version, adapters=updates, records=support, dev=dev)
    if create and not FIT.exists():
        assert not (f.ROOT / "test").exists()
        freeze.commit(FIT, summary)
    assert freeze.hashof(summary) == freeze.hashof(freeze.load(FIT))
    return freeze.hashof(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("preflight", "register", "check", "seal", "pinned"))
    task = parser.parse_args().task
    if task == "preflight":
        preflight()
    else:
        print(task, {"register": register, "check": check, "seal": lambda: pin(True), "pinned": pin}[task]())
