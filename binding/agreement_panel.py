"""Logits on a fixed panel across previously saved direct-response steps.

This is not another draw experiment. Logits for the literal initial tokens
do not decide response validity, agreement or factual correctness.
"""

import os
import time
from argparse import ArgumentParser
from functools import lru_cache

import numpy as np

from . import no_signal as rec
from .assessment import identity
from .freeze import commit, hashof, load
from .learn import render
from .sample import model

ROOT = rec.STUDY / "beginning"
LOG = ROOT / "plan.json"
BATCH = 16
LITERAL = ("Yes", "No")
EXTRA = ("yes", "no", " Yes", " No")


def policy_list(b):
    return [m for m in rec.runs() if int(m.split("-")[1]) == b]


@lru_cache(2)
def panel(b):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True, padding_side="left")

    def tokenize(x):
        return tok.encode(x, add_special_tokens=False)

    choices = [tokenize(k) for k in LITERAL + EXTRA]
    assert all(len(z) == 1 for z in choices)
    options = [z[0] for z in choices]
    assert len(set(options)) == len(options)
    assert options[:2] == [9454, 2753]
    assert tokenize("Yes.")[0] == options[0] and tokenize("No.")[0] == options[1]
    rows = rec.cases("dev")
    texts = [render(tok, x, "base") for x in rows]
    ids = [tokenize(x) for x in texts]
    assert len(ids) == 960 and len(set(x["source"] for x in rows)) == 60
    assert len(set(texts)) == len(rows) and sum(r["match"] for r in rows) == 480
    assert max(map(len, ids)) < 400
    order = np.argsort(list(map(len, ids)), kind="stable").tolist()
    batches = []
    for k in range(0, len(order), BATCH):
        ix = order[k : k + BATCH]
        width = max(len(ids[i]) for i in ix)
        pad = [[tok.pad_token_id] * (width - len(ids[i])) + ids[i] for i in ix]
        mask = [[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in ix]
        assert len(ix) == BATCH and all(x[-1] == 1 for x in mask)
        batches.append((ix, pad, mask))
    return batches, options, hashof([rows, texts, ids, batches, options])


@lru_cache(1)
def design():
    source = load(rec.PLAN)
    assert hashof(source) == "5b9e6f376ee0a3b2f20f7eb79a7430fba523c404854b397c7907142d0c9e64f4"
    return dict(
        parent=hashof(source),
        code=identity(__file__),
        prompt={str(b): panel(b)[2] for b in rec.MODELS},
        adapters={m: {k: v["adapter_model.safetensors"] for k, v in source["stops"][m].items()} for m in rec.runs()},
        backend="Transformers, SDPA, CPU, BF16 base, float32 adapters, no merging. Left padded in fixed groups.",
        batch=BATCH,
        options=LITERAL + EXTRA,
        before="After observing training results, and inspection of a no-gradient block "
        "showing substantial factor movement. No panel logits inspected.",
        question="Does normalized weight displacement affect model scores? Compare adjacent snapshots with no new "
        "gradients and all other adjacent snapshots. Report signed mean change in the Yes-minus-No logit margin, "
        "average absolute change, and probability of Yes under the full vocabulary. "
        "Condition also on truth of the suggestion. Contrast the base to the first saved snapshot separately.",
        unit="All 960 direct prompts in development, supplied independently. Each block contributes once, "
        "with overlapping uniform/vanilla steps removed. Do not treat blocks or prompts as independent realizations. "
        "No statistical generalization. The primary test scores and protocol do not change.",
    )


def verify(create=False):
    obj = design()
    if create and not LOG.exists():
        assert not (ROOT / "scores").exists()
        commit(LOG, obj)
    assert hashof(obj) == hashof(load(LOG))
    return hashof(obj)


def location(b, m, k):
    return ROOT / "scores" / str(b) / (m + f"-step{k}.json")


def base(b):
    import torch
    from transformers import AutoModelForCausalLM

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    model_ref = AutoModelForCausalLM.from_pretrained(
        model(b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    assert all(p.device.type == "cpu" for p in model_ref.parameters())
    model_ref.eval()
    model_ref.requires_grad_(False)
    return model_ref


def attach(net, m, k, prior):
    import torch
    from peft import PeftModel

    folder = rec.checkpoint(m, k)
    assert identity(folder / "adapter_model.safetensors") == design()["adapters"][m][str(k)]
    tag = m + "-" + str(k)
    if isinstance(net, PeftModel):
        net.load_adapter(str(folder), adapter_name=tag, is_trainable=False)
        net.set_adapter(tag)
        assert prior != tag
        net.delete_adapter(prior)
    else:
        assert prior is None
        net = PeftModel.from_pretrained(net, str(folder), adapter_name=tag, is_trainable=False)
    assert net.active_adapters == [tag]
    assert list(net.peft_config) == [tag]
    found = [p for n, p in net.named_parameters() if ".lora_" in n]
    assert len(found) == rec.TENSORS and all(p.dtype == torch.float32 and p.device.type == "cpu" for p in found)
    net.eval()
    net.requires_grad_(False)
    return net, tag


def feed(net, batches, choices, replicate=False):
    import torch

    start = time.monotonic()
    report = {}
    with torch.inference_mode():
        for i, (indices, ids, mask) in enumerate(batches):
            x = torch.tensor(ids, dtype=torch.long)
            m = torch.tensor(mask, dtype=torch.long)
            pos = torch.clamp(m.cumsum(1) - 1, min=0)

            def run_once(x=x, m=m, pos=pos):
                return (
                    net(
                        input_ids=x,
                        attention_mask=m,
                        position_ids=pos,
                        use_cache=False,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                    .logits[:, 0]
                    .float()
                )

            values = run_once()
            assert torch.isfinite(values).all() and values.shape[0] == BATCH
            if i == 0 and replicate:
                assert torch.equal(values, run_once())
            denom = values.logsumexp(-1)
            scores = values[:, choices]
            p = values.softmax(-1)[:, choices]
            assert torch.allclose((scores - denom[:, None]).exp(), p, rtol=4e-5, atol=1.0e-10)
            top = values.argmax(1)
            for j, index in enumerate(indices):
                assert index not in report
                report[index] = dict(scores=scores[j].tolist(), p=p[j].tolist(), best=int(top[j]))
            if (i + 1) % 20 == 0:
                print("block", i + 1, len(batches), round(time.monotonic() - start, 1), flush=True)
    return [report[k] for k in sorted(report)]


def plan(b):
    return [("frozen", 0)] + [(m, t) for m in policy_list(b) for t in rec.stops(m)]


def measure(b):
    import torch
    from transformers import __version__

    stamp = verify()
    batches, choices, _ = panel(b)
    entries = plan(b)
    assert len(entries) == 31
    active = None
    net = None
    did_check = False
    for m, k in entries:
        f = location(b, m, k)
        if not f.exists():
            if net is None:
                net = base(b)
            if k:
                net, active = attach(net, m, k, active)
            else:
                assert active is None
            start = time.monotonic()
            print("Start", b, m, k, flush=True)
            data = feed(net, batches, choices, replicate=not did_check)
            assert len(data) == 960
            did_check = True
            commit(
                f,
                dict(
                    size=b,
                    model=m,
                    step=k,
                    rows=data,
                    plan=stamp,
                    torch=str(torch.__version__),
                    transformers=__version__,
                    threads=torch.get_num_threads(),
                    elapsed=time.monotonic() - start,
                ),
            )
        item = load(f)
        assert item["plan"] == stamp and item["model"] == m and item["step"] == k and item["size"] == b
        print("Checked", b, m, k, len(item["rows"]), round(item["elapsed"], 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("register", "verify", "run"))
    p.add_argument("--size", type=int, choices=rec.MODELS)
    a = p.parse_args()
    if a.action == "run":
        assert a.size in rec.MODELS
        measure(a.size)
    else:
        print(verify(a.action == "register"))
