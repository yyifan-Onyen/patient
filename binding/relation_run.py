"""Read ordinary text or retained states from the same public inventory.

All analysis records stay under the private RAID run. Table entries and
evidence locations are fixed before invoking any query or scorer.
"""

import argparse
import time

from . import relation_store as rel
from . import retention as r
from .assessment import identity
from .freeze import commit, hashof, load

LOCATION = r.HERE / "memory"
TEXT = ("match", "nearest", "rotate", "given")
REMIND = ("cue", "cue-rotate", "cue-only")
REREAD = ("repeat-overlap", "repeat-bridge")
AVAILABLE = TEXT + REMIND + REREAD + r.STANDARD + r.ms.MODES


def build(be, src, memory, methods):
    start = time.monotonic()
    rb = r.native().rb
    scaf = be.scaffold(src)
    saved = be.encode(memory)
    k = len(saved)
    pos = len(scaf.prefix_ids)
    shared = be.forward(scaf.prefix_ids).past_key_values
    states = {}
    evidence = {}

    def text(ids):
        assert 0 < len(ids) <= k
        return rb.forward_ids(be.model, ids, rb.view(shared), pos).past_key_values

    old = [m for m in methods if m in r.STANDARD + r.ms.MODES]
    if old:
        variants, info = r.create(be, src, memory, old)
        states.update(variants)
        evidence["retained"] = info
    for key in methods:
        if key in old:
            continue
        if key in REREAD:
            mode = key.split("-")[-1]
            ids, trace = r.ms.select(src, memory, be.tokenizer, [mode])
            ii = ids[mode]["tokens"]
            selected = [scaf.history_ids[i] for i in ii]
            if mode in old:
                assert ii == evidence["retained"]["selected"][mode]["tokens"]
            states[key] = text(selected)
            evidence[key] = dict(tokens=ii, quality=trace)
            continue
        variant = key if key in TEXT else ("rotate" if key == "cue-rotate" else "match")
        packed, style, links = rel.serialize(src, memory, be.tokenizer, variant)
        evidence[key] = dict(
            length=len(packed), style=style, ids=hashof(packed), links=hashof([vars(g) for g in links])
        )
        if key in TEXT:
            states[key] = text(packed)
        else:
            assert key in REMIND
            extra = be.encode("\n")
            # Compute the same K contextual states for the unmodified list.
            # Include the inferred pairs immediately before it during capture only.
            scaffold = scaf.generation_ids if key != "cue-only" else scaf.prefix_ids
            prompt = scaffold + packed + extra
            bank = be.forward(prompt + saved).past_key_values
            tail = rb.slice_cache(bank, len(prompt), len(prompt) + k)
            states[key] = rb.compose(shared, be.rebase(tail, len(prompt), pos))
    lengths = {m: t.get_seq_length() - pos for m, t in states.items()}
    assert set(states) == set(methods)
    for key, n in lengths.items():
        if key != "full":
            assert (0 < n <= k) and (key in TEXT or n == k)
            assert rb.equal(rb.slice_cache(states[key], 0, pos), shared)
    return states, dict(
        lengths=lengths, budget=k, p=pos, n=len(scaf.history_ids), trace=evidence, sec=time.monotonic() - start
    )


def version():
    return dict(
        driver=identity(__file__),
        serializer=identity(rel.__file__),
        backend=identity(r.__file__),
        selection=identity(r.ms.__file__),
    )


def run(size, backend, split, methods, idx):
    assert backend == "cuda" or split == "dev"
    pairs = r.rows(split)
    if split != "dev":
        from .retention_lock import permitted

        permitted(size, split, methods)
    be, spec, hardware = r.prepare(size, backend)
    info = dict(code=version(), execution=spec, split=split, methods=methods)
    folder = LOCATION / split / str(size) / hashof(info)
    commit(folder / "manifest.json", info)
    print(folder, hardware, flush=True)
    start = time.monotonic()
    for i in idx:
        q = pairs[i]
        path = folder / f"{i:04d}.json"
        if not path.exists():
            result = r.evaluate(be, q, methods, make=build)
            commit(
                path, dict(pair=hashof(q), index=i, result=result, hardware=hardware, joint=r.joint(result, methods))
            )
        rec = load(path)
        assert rec["pair"] == hashof(q) and rec["joint"] == r.joint(rec["result"], methods)
        print(
            i,
            round(time.monotonic() - start, 2),
            " ".join(f"{m}:{sum(w['changed'])}/{sum(w['unchanged'])}" for m, w in rec["joint"].items()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=(4, 8, 14))
    p.add_argument("split", choices=r.FILES)
    p.add_argument("--methods", nargs="+", required=True, choices=AVAILABLE)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    assert 0 <= args.start < (args.stop or r.COUNT[args.split]) <= r.COUNT[args.split]
    assert len(set(args.methods)) == len(args.methods)
    idx = range(args.start, args.stop or r.COUNT[args.split], args.stride)
    run(args.size, args.backend, args.split, args.methods, idx)
