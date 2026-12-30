"""One retained key and value per original inventory token, at its original position.

Every writer starts from the same public history and a fixed prefix.
The reader accepts only a Qwen3 cache, not a selected string, slots, a
mapping, offsets, hidden facts or the indices used by this offline audit.
"""

import argparse
import time

import numpy as np

from . import entry_order as slot
from . import relation_store as encoder
from . import retention as r
from .freeze import commit, hashof, load

BASE = r.HERE / "entry-context"


def build(be, src, memory, methods):
    import torch

    start = time.perf_counter()
    runtime = r.native()
    rb = runtime.rb
    selection = runtime.selection
    ids = be.encode(memory)
    k = len(ids)
    scaf = be.scaffold(src)
    p = len(scaf.prefix_ids)
    offset = len(scaf.generation_ids)
    assert scaf.history_ids == be.encode(src)
    layouts = slot.compile_plans(src, memory, be.tokenizer, methods)
    # Using a view keeps all candidate conditions independent.
    shared = be.forward(scaf.prefix_ids).past_key_values
    history = be.forward(scaf.generation_ids).past_key_values
    assert shared.get_seq_length() == p and history.get_seq_length() == offset
    prefix_time = time.perf_counter() - start
    states = {}
    proof = {}
    for tag, writer in layouts.items():
        s = time.perf_counter()
        body = list(writer.ids)
        assert [body[i] for i in writer.slots] == ids
        cache = be.forward(body, rb.view(history), offset).past_key_values
        assert cache.get_seq_length() == offset + len(body) and history.get_seq_length() == offset
        absolute = [offset + i for i in writer.slots]
        picked = selection.gather_global(cache, absolute)
        old = torch.tensor([absolute])
        new = torch.arange(p, p + k).unsqueeze(0)
        rebased = selection.rebase_heads(picked, old, new, be.rotary())
        states[tag] = present = rb.compose(shared, rebased)
        assert present.get_seq_length() == p + k
        assert rb.equal(rb.slice_cache(present, 0, p), shared)
        assert all(torch.equal(x.values, y.values) for x, y in zip(picked.layers, rebased.layers, strict=True))
        proof[tag] = dict(
            **slot.plain_trace(writer),
            teacher=offset + len(body),
            bytes=rb.kv_bytes(present, p),
            seconds=time.perf_counter() - s,
        )
        del cache, picked, rebased
    assert len({q["bytes"] for q in proof.values()}) == 1
    assert all(q["visible"] == hashof(ids) for q in proof.values())
    # The value projections of the very first layer precede all contextual
    # attention. Compare them across writers as a check on slot restoration.
    initial = [v.layers[0].values[..., p:, :].float() for v in states.values()]
    discrepancy = max(float(torch.max(torch.abs(t - initial[0]))) for t in initial)
    assert np.isfinite(discrepancy)
    return states, dict(
        budget=k,
        n=len(scaf.history_ids),
        p=p,
        writer=proof,
        first=discrepancy,
        sec=time.perf_counter() - start,
        prefix_seconds=prefix_time,
    )


def files():
    return {
        key: r.identity(path)
        for key, path in dict(
            program=__file__, encoder=encoder.__file__, layout=slot.__file__, backend=r.__file__
        ).items()
    }


def pilot(size, methods, start, stop):
    """Small, exploratory CPU panel on the public development material."""
    part = "dev"
    pairs = r.rows(part)
    assert 0 <= start < stop <= len(pairs)
    be, spec, hardware = r.prepare(size, "cpu")
    info = dict(execution=spec, source=files(), methods=methods, part=part)
    folder = BASE / "pilot" / str(size) / hashof(info)
    commit(folder / "manifest.json", info)
    print(folder, hardware, flush=True)
    start_time = time.monotonic()
    for i in range(start, stop):
        pair = pairs[i]
        dest = folder / f"{i:04d}.json"
        if not dest.exists():
            row = r.evaluate(be, pair, methods, make=build)
            commit(dest, dict(index=i, pair=hashof(pair), result=row, joint=r.joint(row, methods)))
        obj = load(dest)
        assert obj["index"] == i and obj["pair"] == hashof(pair)
        print(
            i,
            round(time.monotonic() - start_time, 2),
            pair["scenario"],
            [w["trace"]["first"] for w in obj["result"].values()],
            *(f"{m}:{sum(rec['changed'])}/{sum(rec['unchanged'])}" for m, rec in obj["joint"].items()),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=(4, 8))
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("methods", nargs="+")
    opts = parser.parse_args()
    pilot(opts.size, opts.methods, opts.start, opts.stop)
