"""Test displacement, adjacency and causal direction without changing inventory size.

Inputs are a single public history and the common inventory. All designs
are bijections on slots. The scorer cannot observe the temporary orders.
"""

import time
from collections import defaultdict

from . import entry_order as writer
from . import retention as data
from .freeze import hashof

STYLES = ("plain", "weave", "weave-rotate", "precede", "align")
MOVE = "weave"


def layout(ids, order):
    n = len(ids)
    assert sorted(order) == list(range(n))
    slots = [None] * n
    for i, j in enumerate(order):
        slots[j] = i
    result = writer.Layout(tuple(ids[j] for j in order), tuple(slots), 0, sum(i != j for i, j in enumerate(order)))
    assert [result.ids[i] for i in result.slots] == ids
    return result


def prepose(ids, owners):
    """Put each assigned value just before the first associated subject."""
    place = defaultdict(list)
    for entry, subjects in owners.items():
        place[min(x.lo for x in subjects)].extend(range(entry.lo, entry.hi))
    moved = {i for span in place.values() for i in span}
    order = []
    for j in range(len(ids)):
        order.extend(place.get(j, ()))
        if j not in moved:
            order.append(j)
    return layout(ids, order)


def parallel(ids, owners, memory, tokenizer):
    """Keep groups and separators in place, order their values by association."""
    groups = writer.links.inventory_groups(memory)
    slots = writer.locate(
        memory, tokenizer(memory, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"], groups
    )
    moves = {}
    skip = set()
    for _, values in slots:
        # Preserve the original order of values with no associated subject.
        targets = sorted(values, key=lambda r: min((p.lo for p in owners.get(r, ())), default=len(ids)))
        for current, wanted in zip(values, targets, strict=True):
            moves[current.lo] = range(wanted.lo, wanted.hi)
            skip.update(range(current.lo, current.hi))
    order = []
    for j in range(len(ids)):
        order.extend(moves.get(j, ()))
        if j not in skip:
            order.append(j)
    return layout(ids, order)


def options(src, memory, tokenizer):
    out = writer.compile_plans(src, memory, tokenizer, STYLES[:3])
    ids, owners, _, _ = writer.plan(src, memory, tokenizer)
    out["precede"] = prepose(ids, owners)
    out["align"] = parallel(ids, owners, memory, tokenizer)
    assert tuple(out) == STYLES
    n = len(ids)
    for x in out.values():
        assert len(x.ids) == n and x.extra == 0
        assert sorted(x.slots) == list(range(n)) and [x.ids[i] for i in x.slots] == ids
    return out


def build(be, src, memory, styles=STYLES):
    """Use the archived rotary and key selection code with the five layouts."""
    import torch

    assert set(styles) <= set(STYLES)
    rb, selection = data.native().rb, data.native().selection
    scaffold = be.scaffold(src)
    p = len(scaffold.prefix_ids)
    offset = len(scaffold.generation_ids)
    ids = be.encode(memory)
    k = len(ids)
    start = time.monotonic()
    orders = options(src, memory, be.tokenizer)
    shared = be.forward(scaffold.prefix_ids).past_key_values
    history = be.forward(scaffold.generation_ids).past_key_values
    assert shared.get_seq_length() == p and history.get_seq_length() == offset
    base_time = time.monotonic() - start
    bank = {}
    proof = {}
    for name in styles:
        t = time.monotonic()
        seq = orders[name]
        cache = be.forward(list(seq.ids), rb.view(history), offset).past_key_values
        assert cache.get_seq_length() == offset + k and history.get_seq_length() == offset
        absolute = [offset + j for j in seq.slots]
        items = selection.gather_global(cache, absolute)
        new = torch.arange(p, p + k).unsqueeze(0)
        carried = selection.rebase_heads(items, torch.tensor([absolute]), new, be.rotary())
        assert all(torch.equal(x.values, y.values) for x, y in zip(items.layers, carried.layers, strict=True))
        bank[name] = state = rb.compose(shared, carried)
        assert state.get_seq_length() == p + k and rb.equal(rb.slice_cache(state, 0, p), shared)
        proof[name] = dict(**writer.plain_trace(seq), bytes=rb.kv_bytes(state, p), seconds=time.monotonic() - t)
        del cache, items, carried
    assert len({item["bytes"] for item in proof.values()}) == 1
    assert all(x["visible"] == hashof(ids) for x in proof.values())
    initial = [v.layers[0].values[..., p:, :].float() for v in bank.values()]
    first = max(float(torch.amax(torch.abs(t - initial[0]))) for t in initial)
    assert first < 0.01
    return bank, dict(prefix=p, length=k, teacher=k + offset, shared=base_time, writer=proof, first=first)


def tests():
    ids = list(range(12))
    a, b, x, y = [writer.Place(str(i), i, i + j) for i, j in ((0, 2), (2, 1), (5, 2), (9, 2))]
    z = prepose(ids, {y: [b], x: [a]})
    assert z.ids == (5, 6, 0, 1, 9, 10, 2, 3, 4, 7, 8, 11)
    assert writer.rearrange(ids, {y: [b], x: [a]}).ids == (0, 1, 5, 6, 2, 9, 10, 3, 4, 7, 8, 11)
    assert layout(ids, list(reversed(ids))).ids == tuple(reversed(ids))


if __name__ == "__main__":
    tests()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(data.model(14), local_files_only=True)
    for split in ("dev", "B", "nat"):
        receipts = []
        for item in data.rows(split):
            memory = data.inventory(item, data.native().rb)
            for branch in data.BRANCHES:
                orders = options(item[branch]["history_text"], memory, tok)
                receipts.append({k: hashof(v.slots) for k, v in orders.items()})
        print(
            split,
            len(receipts),
            hashof(receipts),
            {k: sum(x[k] == x[MOVE] for x in receipts) for k in STYLES},
            flush=True,
        )
