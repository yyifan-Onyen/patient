"""Blind statement-only check for the exploratory memo surfaces.

Both name permutations are read. The original two independent text judges,
option rotations, unknown choice and log-probability rule are unchanged.
The earlier note-body judgments still apply because the notes are identical.
"""

import argparse
import time
from functools import lru_cache

import numpy as np

from . import memo_prefix as px
from . import memo_review as r
from . import prefix_read
from .assessment import identity
from .freeze import commit, hashof, load

ROOT = px.ROOT / "judges"


@lru_cache(None)
def plan(write=False):
    description = dict(
        read=prefix_read.plan(),
        parent=r.plan(),
        script=identity(__file__),
        tests="Both independent judges. Each of four surfaces and two name assignments. "
        "Each statement read alone. Keep every item in analysis.",
        words=list(px.SURFACES),
    )
    path = ROOT / "plan.json"
    if write:
        assert not any((ROOT / k).exists() for k in px.m.N)
        commit(path, description)
    assert load(path) == description
    return hashof(description)


@lru_cache(None)
def inventory(part):
    sources = {}
    ledger = []
    for key in px.SURFACES:
        group = px.items(part, key)
        control = px.parent.items(part, "authored")
        assert len(group) == len(control)
        for a, b in zip(group, control, strict=True):
            assert a["public"].memos == b["public"].memos
            assert a["active"] == b["active"] and a["by_note"] == b["by_note"] and a["correct"] == b["correct"]
        for j, example in enumerate(px.m.designs(part)):
            for c in (0, 1):
                q = group[8 * j + 2 * c]
                value = q["public"]
                request = r.status(value.status, sorted(value.labels))
                address = hashof(request)
                assert sources.setdefault(address, request) == request
                target = request[2].index(value.labels[q["active"]])
                assert target < 2 and q["source"] == example.subject
                ledger.append((key, j, c, address, target))
    return sources, ledger


def chunks(part, judge):
    assert judge in r.REVIEWERS
    portal = {}
    for query in inventory(part)[0].values():
        for text, _ in r.forms(query):
            assert portal.setdefault(hashof(text), text) == text
    codes = sorted(portal)
    for start in range(0, len(codes), r.CHUNK):
        keys = codes[start : start + r.CHUNK]
        path = ROOT / part / judge / f"{start:06d}.json"
        tag = dict(plan=plan(), part=part, reader=judge, offset=start, inputs=keys)
        yield path, tag, [portal[t] for t in keys]


def run(judge):
    from vllm import LLM, SamplingParams

    model, encode, choices = r.engine_setup(judge)
    device = r.hardware()
    print(plan(), device, flush=True)
    lm = LLM(
        model=str(model),
        dtype="bfloat16",
        seed=404,
        max_model_len=r.LIMIT,
        gpu_memory_utilization=0.84,
        max_num_seqs=256,
        disable_log_stats=True,
        generation_config="vllm",
    )
    cfg = SamplingParams(
        max_tokens=1, temperature=0.0, seed=404, logprobs=4, logprob_token_ids=choices, detokenize=False
    )
    for part in px.m.N:
        for path, tag, items in chunks(part, judge):
            if not path.exists():
                batch = [dict(prompt_token_ids=encode(t)) for t in items]
                start = time.monotonic()
                out = lm.generate(batch, cfg, use_tqdm=False)
                duration = time.monotonic() - start
                values = [[float(a.outputs[0].logprobs[0][k].logprob) for k in choices] for a in out]
                commit(
                    path,
                    dict(
                        tag=tag,
                        hardware=device,
                        scores=values,
                        length=[len(x["prompt_token_ids"]) for x in batch],
                        seconds=duration,
                    ),
                )
            obj = r.validate(path, tag, items)
            print(part, judge, tag["offset"], len(items), round(obj["seconds"], 2), flush=True)


def grade(part, judge):
    scores = {}
    refs = []
    for path, tag, items in chunks(part, judge):
        doc = r.validate(path, tag, items)
        scores.update(zip(tag["inputs"], doc["scores"], strict=True))
        refs.append(identity(str(path)))
    questions, ledger = inventory(part)
    answers = {}
    for key, item in questions.items():
        rows = r.forms(item)
        answers[key] = r.reading([scores[hashof(s)] for s, _ in rows], [p for _, p in rows])
    n = len(px.m.designs(part))
    data = {key: np.full((n, 2), -1, dtype=int) for key in px.SURFACES}
    for name, j, c, address, target in ledger:
        pred = answers[address]["index"]
        assert data[name][j, c] == -1
        data[name][j, c] = int(2 if pred == 2 else pred != target)
    assert all(np.isin(x, [0, 1, 2]).all() for x in data.values())
    return data, refs


def report(part):
    names = list(r.REVIEWERS)
    values = {}
    receipts = {}
    for judge in names:
        values[judge], receipts[judge] = grade(part, judge)
    summary = {}
    for k in px.SURFACES:
        u, v = [values[q][k] for q in names]
        both = ((u == 0) & (v == 0)).all(1)
        counts = dict(
            both=int(both.sum()),
            by_reader={
                q: dict(
                    correct=int((values[q][k] == 0).sum()),
                    disagree=int((values[q][k] == 1).sum()),
                    unknown=int((values[q][k] == 2).sum()),
                )
                for q in names
            },
            same=int((u == v).sum()),
        )
        summary[k] = counts
        print(part, k, counts)
    commit(
        ROOT / part / "review.json",
        dict(
            plan=plan(),
            refs=receipts,
            summary=summary,
            result={q: {k: v.tolist() for k, v in z.items()} for q, z in values.items()},
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("job", choices=("register", "audit", "run", "report"))
    a.add_argument("--judge", choices=r.REVIEWERS)
    args = a.parse_args()
    print(plan(args.job == "register"), flush=True)
    if args.job == "run":
        run(args.judge)
    elif args.job == "report":
        for split in px.m.N:
            report(split)
    elif args.job == "audit":
        for split in px.m.N:
            questions, ledger = inventory(split)
            assert len(ledger) == 8 * len(px.m.designs(split))
            for reviewer in r.REVIEWERS:
                rows = sum(len(v[-1]) for v in chunks(split, reviewer))
                print(split, reviewer, len(questions), len(ledger), rows, hashof(ledger))
