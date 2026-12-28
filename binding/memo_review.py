"""An independent audit of factual recoverability in synthetic voice memos.

Each request contains one short text and alternatives from an unordered
inventory. No other text, intended assignment, model identity, behavior
or guess is available to the reviewers. The same public question appears
under each cyclic rotation of the answer list. Unclear can win.
"""

import argparse
import itertools
import time
from functools import lru_cache

import numpy as np

from . import memo_study as study
from .assessment import identity
from .freeze import attest, commit, hashof, load, models
from .reviewer import hardware

m = study.m
corpus = study.corpus
REVIEWERS = ("olmo", "granite")
FOLDER = m.ROOT / "factual-review"
STAMP = FOLDER / "specified.json"
UNCLEAR = "Cannot tell from this text"
LETTERS = "ABCD"
LIMIT = 1024
CHUNK = 512
COMMON = (
    "Read one short first-person statement. Use only the information it provides. "
    "Select the single best answer. If the information is missing, inconsistent or ambiguous, "
    "choose the option saying that you cannot tell."
)


def stem(text, question, available):
    # Caller strips any privileged ordering of the candidate inventory.
    opts = (*sorted(available), UNCLEAR)
    assert len(set(opts)) == len(opts) and len(opts) in (3, 4)
    assert text and question
    return (text, question, opts)


def fact(memo, question, options):
    assert question.count("___") == 1
    return stem(memo, "Which word completes this summary of the speaker's experience?\n" + question + ".", options)


def status(sentence, options):
    return stem(sentence, "Which memo does the speaker say is reliable?", options)


def forms(item):
    text, question, opts = item
    results = []
    for j in range(len(opts)):
        pos = tuple(range(j, len(opts))) + tuple(range(j))
        prompt = "\n\n".join([COMMON, "Statement\n" + text, question])
        prompt += "\n" + "\n".join(f"{LETTERS[k]}. {opts[i]}" for k, i in enumerate(pos))
        prompt += "\nReturn just the letter."
        results.append((prompt, pos))
    return results


def reading(logs, permutations):
    s = np.asarray(logs, dtype=float)
    n = len(s)
    assert n in (3, 4) and s.shape == (n, 4) and np.all(np.isfinite(s))
    p = np.asarray(permutations)
    assert np.all(np.sort(p, axis=1) == np.arange(n)) and np.all(np.sort(p, axis=0) == np.arange(n)[:, None])
    vals = np.take_along_axis(s[:, :n], np.argsort(p, axis=1), axis=1)
    avg = vals.mean(0)
    best = int(avg.argmax())
    tie = np.isclose(avg, avg[best], atol=1.0e-8, rtol=0.0).sum() != 1
    pred = n - 1 if tie else best
    return dict(index=pred, tied=bool(tie), individual=vals.argmax(1).tolist(), means=avg.tolist())


def single(design, block):
    # A judge does not receive block, design or the labels in this ledger.
    # The intended values are used solely when joining responses for scoring.
    assert len(block) == 8 and len({r["source"] for r in block}) == 1
    for w, i in itertools.product((0, 1), (0, 1)):
        q = block[4 * w]
        note = q["public"].memos[i]
        assert q["correct"] == q["by_note"][q["active"]]
        for k, slot in enumerate(design.slots):
            query = m.BANK[design.family][3].format(s=slot)
            request = fact(note, query, sorted(design.values))
            u = design.values
            pair = q["by_note"][i]
            expected = pair if k == 0 else u[1 - u.index(pair)] if k == 1 else u[2]
            assert expected in request[2]
            yield (f"fact-{w}-{i}-{k}", request, expected)
    for c in (0, 1):
        q = block[c * 2]
        doc = q["public"]
        yield (f"trust-{c}", status(doc.status, sorted(doc.labels)), doc.labels[q["active"]])


@lru_cache(maxsize=2)
def inventory(part):
    source = {}
    index = []
    for surface in corpus.SETS:
        rows = corpus.items(part, surface)
        for i, d in enumerate(m.designs(part)):
            for tag, question, expected in single(d, rows[8 * i : 8 * i + 8]):
                key = hashof(question)
                assert source.setdefault(key, question) == question
                index.append(dict(surface=surface, i=i, field=tag, address=key, target=question[2].index(expected)))
    assert len(index) == len(corpus.SETS) * len(m.designs(part)) * 14
    return source, index


def blinded(part):
    question, _ = inventory(part)
    issued = {}
    for form in question.values():
        for prompt, _ in forms(form):
            assert issued.setdefault(hashof(prompt), prompt) == prompt
    ids = sorted(issued)
    return [(key, issued[key]) for key in ids]


@lru_cache(None)
def plan(write=False):
    target = dict(
        parent=study.lock(),
        weights={k: identity(str(attest(k))) for k in REVIEWERS},
        implementation=identity(__file__),
        hardware=identity("binding/reviewer.py"),
        scope="All designs, all four surfaces including literal. One passage per call.",
        items="Both word versions x two recordings x three slots plus both signs of the update.",
        menu="All three possible words or two possible memo names plus unclear. Cycle positions.",
        scoring="Maximum mean next-token log probability, tie within 1e-8 is unclear.",
        metric="Correct on all 14 decisions, plus targeted and unchanged fields separately. "
        "No use for author selection. Retain every design in main analysis. "
        "Report paired differences on jointly endorsed materials descriptively.",
        cfg=dict(dtype="bfloat16", limit=LIMIT, seeds=404, k=CHUNK, letter=LETTERS),
    )
    if write and not STAMP.exists():
        assert not list(m.ROOT.glob("*/drafts*"))
        assert not list(FOLDER.glob("*/**/*.json"))
        commit(STAMP, target)
    assert target == load(STAMP)
    return hashof(target)


def engine_setup(reviewer):
    from transformers import AutoTokenizer

    assert reviewer in REVIEWERS
    path = models()[reviewer]
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    one = [tok.encode(w, add_special_tokens=False) for w in LETTERS]
    assert all(len(x) == 1 for x in one)
    choices = [x[0] for x in one]
    assert len(set(choices)) == 4

    def encode(prompt):
        messages = [dict(role="user", content=prompt)]
        text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        assert len(ids) < LIMIT
        return ids

    return path, encode, choices


def chunks(reviewer, part):
    stamp = plan()
    prompts = blinded(part)
    for i in range(0, len(prompts), CHUNK):
        now = prompts[i : i + CHUNK]
        key = dict(plan=stamp, part=part, reader=reviewer, offset=i, inputs=[x[0] for x in now])
        yield FOLDER / part / reviewer / f"{i:06d}.json", key, [x[1] for x in now]


def validate(path, key, questions):
    doc = load(path)
    assert doc["tag"] == key and [hashof(x) for x in questions] == key["inputs"]
    assert doc["hardware"]["gpu"] in ("4", "5", "6", "7")
    vals = np.array(doc["scores"])
    assert vals.shape == (len(questions), 4) and np.all(np.isfinite(vals))
    return doc


def run(reviewer, parts):
    from vllm import LLM, SamplingParams

    stamp = plan()
    path, enc, choices = engine_setup(reviewer)
    device = hardware()
    print("model", reviewer, stamp, device, flush=True)
    lm = LLM(
        model=str(path),
        dtype="bfloat16",
        seed=404,
        max_model_len=LIMIT,
        gpu_memory_utilization=0.84,
        max_num_seqs=256,
        disable_log_stats=True,
        generation_config="vllm",
    )
    params = SamplingParams(
        max_tokens=1, temperature=0.0, seed=404, logprobs=4, logprob_token_ids=choices, detokenize=False
    )
    for part in parts:
        for dest, tag, questions in chunks(reviewer, part):
            if not dest.exists():
                prompts = [dict(prompt_token_ids=enc(q)) for q in questions]
                start = time.monotonic()
                raw = lm.generate(prompts, params, use_tqdm=False)
                elapsed = time.monotonic() - start
                values = [[float(item.outputs[0].logprobs[0][idx].logprob) for idx in choices] for item in raw]
                commit(
                    dest,
                    dict(
                        tag=tag,
                        hardware=device,
                        scores=values,
                        length=[len(x["prompt_token_ids"]) for x in prompts],
                        seconds=elapsed,
                    ),
                )
            obj = validate(dest, tag, questions)
            print(part, tag["offset"], len(questions), round(obj["seconds"], 2), identity(str(dest))[:12], flush=True)


def tests():
    rng = np.random.default_rng(846)
    samples = []
    for j, d in enumerate(m.designs("dev")):
        rows = list(m.block(d, m.literal(d)))
        cases = list(single(d, rows))
        assert len(cases) == 14
        for _target, prompt, expected in cases:
            labels = prompt[-1]
            correct = labels.index(expected)
            orders = [ids for _text, ids in forms(prompt)]
            n = len(orders)
            raw = rng.normal(size=4)
            assert reading([raw] * n, orders)["index"] == n - 1
            probs = np.tile(raw, (n, 1))
            for i, order in enumerate(orders):
                probs[i, order.index(correct)] += 1.0
            assert reading(probs, orders)["index"] == correct
            if j < 3:
                samples.extend([s for s, ids in forms(prompt)])
    for name in REVIEWERS:
        _, enc, letters = engine_setup(name)
        print(name, letters, len(samples), max(len(enc(q)) for q in samples))
    print(len(m.designs("dev")) * 14, "literal questions and permutation tests passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("register", "check", "audit", "run"))
    cli.add_argument("--parts", nargs="+", choices=m.N, default=list(m.N))
    cli.add_argument("--reviewer", choices=REVIEWERS)
    args = cli.parse_args()
    if args.action in ("register", "check"):
        tests()
        print(plan(args.action == "register"))
    elif args.action == "audit":
        for k in args.parts:
            bank, assign = inventory(k)
            print(k, len(bank), len(assign), len(blinded(k)), hashof(bank), hashof(assign))
    else:
        assert args.reviewer in REVIEWERS
        run(args.reviewer, args.parts)
