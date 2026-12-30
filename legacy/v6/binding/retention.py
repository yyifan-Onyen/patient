"""Budget-matched, question-independent history retention on CarryKV.

This module links to a local, checksum-pinned copy of the public MIT reader.
No reference answers or prompt records are loaded by the selector.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from . import mention_spans as ms
from .assessment import identity
from .freeze import attest, commit, hashof, load
from .sample import OUT, ROOT, model

REPO = "88be04a8b1ad57884983836c8428b3005496587f"
REV = "13a2b7cc32b2320c6eaed244907e012a76a15307"
ARCHIVE = "8a8593289c8432f22146143a7057028fbeb73b87706c42bfc18f92c23d1c9bd2"
BASE = ROOT / "downloads" / "carrykv"
CODE = BASE / ("CarryKV-" + REPO)
DATA = BASE / ("inputs-" + REV)
HERE = OUT / "retention"
FILES = dict(
    dev="inputs/controlled/development.jsonl", B="inputs/controlled/B.jsonl", nat="inputs/natrel/natrel_pairs.jsonl"
)
COUNT = dict(dev=64, B=200, nat=120)
STANDARD = ("full", "carry", "text")
BRANCHES = ("H0", "H1")


@lru_cache(maxsize=1)
def verify():
    assert identity(BASE / "code.zip") == ARCHIVE
    with ZipFile(BASE / "code.zip") as z:
        for rel in z.namelist():
            if rel.endswith((".py", ".json", "/data.sha256")):
                assert (BASE / rel).read_bytes() == z.read(rel)
    manifest = {}
    for line in (CODE / "data.sha256").read_text().splitlines():
        check, name = line.split("  ")
        manifest[name] = check
    actual = {}
    for f in sorted(DATA.rglob("*")):
        if f.is_file():
            name = f.relative_to(DATA).as_posix()
            actual[name] = identity(f)
            assert actual[name] == manifest[name], name
    assert len(actual) == 32 and all(x in actual for x in FILES.values())
    return hashof(actual)


@lru_cache(maxsize=1)
def native():
    verify()
    sys.path[:0] = [str(CODE / "native"), str(CODE)]
    import carrykv.cache
    import core
    import natrel
    import selection

    for mod in (core, natrel, selection, carrykv.cache):
        assert Path(mod.__file__).resolve().is_relative_to(CODE.resolve())
    return SimpleNamespace(rb=core, nr=natrel, selection=selection)


def rows(split):
    if split != "dev":
        from .retention_lock import check

        check()
    verify()
    pairs = [json.loads(z) for z in (DATA / FILES[split]).read_text().splitlines()]
    assert len(pairs) == len({p["id"] for p in pairs}) == COUNT[split]
    return pairs


def inventory(pair, rb):
    if "memory_text" in pair:
        return pair["memory_text"]
    assert rb.source_role_sets(pair["H0"]) == rb.source_role_sets(pair["H1"])
    return rb.memory_text(pair)


def prepare(b, backend):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert b in (4, 8, 14)
    if backend == "cuda":
        from .response_study import device

        hardware = device(min(b, 8))
    else:
        assert backend == "cpu" and not os.environ.get("CUDA_VISIBLE_DEVICES", "")
        hardware = dict(threads=torch.get_num_threads())
    name = f"Qwen/Qwen3-{b}B"
    software = native()
    published = load(DATA / "models.json")[name]
    rev = software.rb.PINNED[name]
    assert published["model_revision"] == rev and model(b).endswith("-" + rev[:8])
    manifest = attest("q14" if b == 14 else str(b))
    assert all(Path(f).parent == Path(model(b)) for f in load(manifest))
    tokenizer = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(
        model(b), dtype=torch.bfloat16, device_map={"": backend}, attn_implementation="eager", local_files_only=True
    )
    lm.eval()
    be = software.rb.Qwen3Backend(name=name, model=lm, tokenizer=tokenizer)
    assert be.device.type == backend and all(p.dtype == torch.bfloat16 for p in lm.parameters())
    spec = dict(
        size=b,
        backend=backend,
        weights=identity(manifest),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        source=REPO,
        revision=REV,
        assets=verify(),
        driver=identity(__file__),
        selector=identity(ms.__file__),
    )
    return be, spec, hardware


def create(be, src, memory, methods):
    """This boundary is the entire input of the memory compressor."""
    rb, ret = native().rb, native().selection
    scaf = be.scaffold(src)
    h0 = len(scaf.head_ids)
    pos = len(scaf.prefix_ids)
    ids = be.encode(memory)
    k = len(ids)
    assert scaf.history_ids == be.encode(src)
    start = time.monotonic()
    chosen, record = ms.select(src, memory, be.tokenizer, [m for m in methods if m in ms.MODES])
    assert k == record["budget"] and record["length"] == len(scaf.history_ids)
    states = {}
    prefix = be.forward(scaf.prefix_ids).past_key_values
    if "carry" in methods:
        captured, offset = be.teacher_force(scaf, ids)
        assert offset == len(scaf.generation_ids)
        orig = rb.slice_cache(captured, offset, offset + k)
        states["carry"] = rb.compose(prefix, be.rebase(orig, offset, pos))
    else:
        captured = be.forward(scaf.generation_ids).past_key_values
    if "text" in methods:
        states["text"] = rb.forward_ids(be.model, ids, rb.clone(prefix), pos).past_key_values
    if "full" in methods:
        states["full"] = be.forward(be.full_ids(src)).past_key_values
    for m, sel in chosen.items():
        assert len(sel["tokens"]) == k and min(sel["tokens"]) >= 0 and max(sel["tokens"]) < len(scaf.history_ids)
        states[m] = ret.retained_cache(be, captured, prefix, h0, sel["tokens"], pos)
    assert set(states) == set(methods)
    assert all(v.get_seq_length() == pos + k for m, v in states.items() if m != "full")
    return states, dict(p=pos, selected=chosen, **record, sec=time.monotonic() - start)


def evaluate(be, pair, methods, make=create):
    import torch

    rb, nr = native().rb, native().nr
    base = rb.base_config()
    nat = "memory_text" in pair
    memory = inventory(pair, rb)
    outputs = {}
    with torch.inference_mode():
        for key in BRANCHES:
            row = pair[key]
            states, trace = make(be, row["history_text"], memory, methods)
            start = time.monotonic()
            tests = []
            for q in row["questions"]:
                if nat:
                    prompt = nr.READER.format(question=q["question"])
                elif q["relation"] in rb.ROLES:
                    prompt = rb.query_text(q, "R0", base)
                else:
                    # Three additional role types occur only on controlled
                    # development records. Apply the same source template.
                    suffix = " " + base["question_suffix"]
                    assert pair["scenario"] == "multi_role16" and q["question"].endswith(suffix)
                    prompt = rb.READERS["R0"].format(stem=q["question"].removesuffix(suffix))
                qids = be.query_ids(prompt)
                hits = {}
                for arm, state in states.items():
                    old = state.get_seq_length()
                    gen = be.generate(qids, state)
                    assert state.get_seq_length() == old
                    out = nr.score(gen["answer"], q) if nat else rb.scored(gen, q, base)
                    hits[arm] = dict(
                        correct=out["correct"], tokens=gen["answer_token_ids"], canonical=out["canonical_answer"]
                    )
                tests.append(
                    dict(
                        uid=q["id"],
                        fact=q["fact_id"],
                        changed=q["intervention_target"],
                        gold=hashlib.sha256(q["gold"].encode()).hexdigest(),
                        methods=hits,
                    )
                )
            outputs[key] = dict(trace=trace, tests=tests, sec=time.monotonic() - start)
            del states
    return outputs


def joint(result, methods):
    pairs = {h: {x["fact"]: x for x in result[h]["tests"]} for h in BRANCHES}
    left, right = [pairs[k] for k in BRANCHES]
    assert left.keys() == right.keys() and len(left) == len(result["H0"]["tests"]) == len(result["H1"]["tests"])
    scores = {m: {"changed": [], "unchanged": []} for m in methods}
    for key, x in left.items():
        z = right[key]
        kind = x["changed"]
        assert z["changed"] == kind and (kind == "changed") == (x["gold"] != z["gold"])
        for m in methods:
            scores[m][kind].append(int(x["methods"][m]["correct"] and z["methods"][m]["correct"]))
    return scores


def execute(args):
    assert args.backend == "cuda" or args.split == "dev"
    pairs = rows(args.split)
    methods = args.methods
    assert len(set(methods)) == len(methods) and all(m in STANDARD + ms.MODES for m in methods)
    be, spec, hardware = prepare(args.size, args.backend)
    run = dict(spec=spec, methods=methods, split=args.split)
    folder = HERE / args.split / str(args.size) / hashof(run)
    commit(folder / "manifest.json", run)
    print(folder, hardware, flush=True)
    start = time.monotonic()
    for i in range(args.start, args.stop or len(pairs), args.stride):
        pair = pairs[i]
        path = folder / f"{i:04d}.json"
        if not path.exists():
            result = evaluate(be, pair, methods)
            commit(path, dict(pair=hashof(pair), result=result, hardware=hardware, joint=joint(result, methods)))
        doc = load(path)
        assert doc["pair"] == hashof(pair) and joint(doc["result"], methods) == doc["joint"]
        print(
            i,
            round(time.monotonic() - start, 2),
            " ".join(f"{k}:{sum(v['changed'])}/{sum(v['unchanged'])}" for k, v in doc["joint"].items()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=(4, 8, 14))
    p.add_argument("split", choices=FILES)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--methods", nargs="+", default=[*STANDARD, *ms.MODES])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--stride", type=int, default=1)
    execute(p.parse_args())
