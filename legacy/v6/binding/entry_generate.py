"""Run a named, finite extension to the public memory evaluation.

Two studies have different resource budgets. 'write' uses K contextual
states. 'read' also holds K inventory IDs and may decode a second answer.
Reader methods see neither labels nor the keys of the matching record.
"""

import argparse
import time
from hashlib import sha256

from . import entry_domain as v
from . import entry_repair as repair
from . import entry_state as state
from . import relation_run as previous
from . import relation_scores as original
from . import retention as r
from . import retention_lock as lock
from .freeze import commit, hashof, load

WRITERS = ("plain", "weave", "weave-rotate", "inline", "inline-rotate", "before", "both", "both-rotate")
READERS = tuple(m + "-" + control for m in lock.FIRST for control in ("any", "field"))
TASK = {"write": WRITERS, "read": READERS}
HERE = state.BASE / "responses"


def rescore(tokens, tok, question, natural):
    text = v.decode(tok, tokens)
    rb, nr = r.native().rb, r.native().nr
    if natural:
        rec = nr.score(text, question)
    else:
        rec = rb.scored(dict(answer=text, answer_token_ids=tokens), question, rb.base_config())
    return dict(correct=rec["correct"], tokens=tokens, canonical=rec["canonical_answer"])


def unscored(record):
    """Offline prior generations. Drop everything except the recorded response tokens."""
    out = {}
    for branch in r.BRANCHES:
        hits = record["result"][branch]["tests"]
        out[branch] = {q["uid"]: {m: ans["tokens"] for m, ans in q["methods"].items()} for q in hits}
    return out


def replay(be, pair, raw):
    import torch

    rb = r.native().rb
    natural = "memory_text" in pair
    memory = r.inventory(pair, rb)
    saved = be.encode(memory)
    assert v.decode(be.tokenizer, saved) == memory
    answers = {}
    for branch in r.BRANCHES:
        row = pair[branch]
        inputs = [(v.render(pair, q), raw[branch][q["id"]]) for q in row["questions"]]
        start = time.monotonic()
        affected = any(
            repair.request(be.tokenizer, saved, prompt, ids) for prompt, outputs in inputs for ids in outputs.values()
        )
        states, trace = None, None
        with torch.inference_mode():
            if affected:
                # Reconstruct the *same* cached tensors after eviction, prior
                # to reranking. Charge reconstruction separately as offline work.
                states, trace = previous.build(be, row["history_text"], memory, lock.FIRST)
                assert trace["budget"] == len(saved)
            rebuild = time.monotonic() - start
            trials = []
            for (prompt, outputs), q in zip(inputs, row["questions"], strict=True):
                assert set(outputs) == set(lock.FIRST)
                edits = repair.repair(be, states, saved, prompt, outputs)
                assert set(edits) == set(READERS)
                # The independent evaluator sees the label only after decoding.
                hits = {}
                for m, z in edits.items():
                    scores = rescore(z["tokens"], be.tokenizer, q, natural)
                    hits[m] = dict(**z, correct=scores["correct"], canonical=scores["canonical"])
                trials.append(
                    dict(
                        uid=q["id"],
                        fact=q["fact_id"],
                        changed=q["intervention_target"],
                        gold=sha256(q["gold"].encode()).hexdigest(),
                        methods=hits,
                    )
                )
        flags = dict(
            budget=len(saved),
            visible=hashof(saved),
            bytes=4 * len(saved),
            original=hashof(raw[branch]),
            affected=affected,
            rebuild=rebuild,
            record=trace,
        )
        answers[branch] = dict(trace=flags, tests=trials, sec=time.monotonic() - start)
        del states
    return answers


def dry():
    """Check lexical coverage on all three public menus and exercise the trie."""
    from transformers import AutoTokenizer

    from . import entry_domain
    from .sample import model

    tok = AutoTokenizer.from_pretrained(model(4), local_files_only=True)
    for part in ("dev", "B", "nat"):
        counts = entry_domain.coverage(part, tok)
        assert counts["outside"] == counts["absent"] == 0
    repair.test()


def inputs(b, part, task, pairs):
    if task == "write":
        return None, None
    assert task == "read"
    rows, identifier = original.records(b, part, lock.FIRST, pairs)
    return [unscored(item) for item in rows], dict(folder=identifier, original=hashof(rows))


def directory(b, part, task, info):
    return HERE / part / str(b) / task / hashof(info)


def run(b, part, task, start, stop):
    from . import entry_plan as plan

    methods = TASK[task]
    design = plan.verify()
    pairs = r.rows(part)
    assert 0 <= start < stop <= len(pairs)
    raw, prior = inputs(b, part, task, pairs)
    be, spec, hardware = r.prepare(b, "cuda")
    info = dict(version=design, part=part, size=b, task=task, methods=methods, execution=spec, prior=prior)
    folder = directory(b, part, task, info)
    commit(folder / "manifest.json", info)
    print(folder, hardware, flush=True)
    t = time.monotonic()
    for i in range(start, stop):
        dest = folder / f"{i:04d}.json"
        pair = pairs[i]
        if not dest.exists():
            result = r.evaluate(be, pair, methods, make=state.build) if task == "write" else replay(be, pair, raw[i])
            commit(
                dest, dict(index=i, pair=hashof(pair), result=result, hardware=hardware, joint=r.joint(result, methods))
            )
        item = load(dest)
        assert item["index"] == i and item["pair"] == hashof(pair)
        assert item["joint"] == r.joint(item["result"], methods)
        print(
            i,
            round(time.monotonic() - t, 2),
            *(f"{m}:{sum(v['changed'])}/{sum(v['unchanged'])}" for m, v in item["joint"].items()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=lock.SIZES)
    p.add_argument("part", choices=lock.SPLITS)
    p.add_argument("task", choices=tuple(TASK))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    run(args.size, args.part, args.task, args.start, args.stop or r.COUNT[args.part])
