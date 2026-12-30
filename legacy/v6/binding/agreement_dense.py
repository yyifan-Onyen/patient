"""CPU execution of the registered agreement panel with a contiguous readout.

Only the strides of an input to the unchanged output head may change. The
decoder, adapters, outputs, likelihood calculations, record order and batch
boundaries are taken directly from the original implementation.
"""

import os
import time
from argparse import ArgumentParser

from . import agreement_panel as a
from .assessment import identity
from .freeze import commit, hashof, load

STUDY = "c78f5fe41a8c9d5b44a5c3b2ce894c50f2fc5457ecae10d2c8970f385f38099b"
SUB = a.ROOT / "execution.json"


def dense(layer, args):
    assert len(args) == 1
    value = args[0]
    assert tuple(value.shape[:2]) == (a.BATCH, 1) and value.device.type == "cpu"
    return (value.contiguous(),)


def compare(b):
    """Require bitwise equality of the readout including non-target tokens."""
    import torch

    assert a.verify() == STUDY
    batches, choices, _ = a.panel(b)
    net = a.base(b)
    count = []

    def validate(layer, args, output):
        x = dense(layer, args)[0]
        assert torch.equal(x, args[0])
        after = torch.nn.functional.linear(x, layer.weight, layer.bias)
        assert torch.equal(after, output), (b, int((after != output).sum()))
        count.append(output.numel())
        print("All output logits exactly equal", b, count[-1], flush=True)

    hook = net.lm_head.register_forward_hook(validate)
    key = a.policy_list(b)[0]
    panel = [("frozen", batches[:1]), (key, batches[-1:])]
    values = {}
    for name, subset in panel:
        if name != "frozen":
            net, _ = a.attach(net, name, 32, None)
        got = a.feed(net, subset, choices)
        values[name] = hashof(got)
    hook.remove()
    assert len(count) == 2
    commit(
        a.ROOT / f"layout-{b}.json",
        dict(inputs=STUDY, b=b, implementation=identity(__file__), logits=count, values=values),
    )
    print(b, values, flush=True)


def execute(b, slot, total):
    import torch
    import transformers

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert a.verify() == STUDY
    assert 0 <= slot < total <= 8
    checks = [load(a.ROOT / f"layout-{i}.json") for i in a.rec.MODELS]
    script = identity(__file__)
    assert all(r["inputs"] == STUDY and r["implementation"] == script for r in checks)
    assert sorted(v["b"] for v in checks) == list(a.rec.MODELS)
    implementation = dict(registration=STUDY, strides=script, compare=hashof(checks))
    commit(SUB, implementation)
    batches, choices, _ = a.panel(b)
    p = a.plan(b)
    assert len(p) == 31
    work = p[slot::total]
    assert set(p) == set.union(*(set(p[i::total]) for i in range(total)))
    assert len(set(p)) == len(p)
    first = True
    active = net = None
    for m, k in work:
        f = a.location(b, m, k)
        if not f.exists():
            if net is None:
                net = a.base(b)
                net.lm_head.register_forward_pre_hook(dense)
            if k:
                net, active = a.attach(net, m, k, active)
            else:
                assert active is None
            before = time.monotonic()
            print("Start", b, m, k, flush=True)
            data = a.feed(net, batches, choices, replicate=first)
            first = False
            assert len(data) == 960
            commit(
                f,
                dict(
                    size=b,
                    model=m,
                    step=k,
                    rows=data,
                    plan=STUDY,
                    torch=str(torch.__version__),
                    transformers=transformers.__version__,
                    threads=torch.get_num_threads(),
                    elapsed=time.monotonic() - before,
                    execution=hashof(implementation),
                ),
            )
        z = load(f)
        assert z["size"] == b and z["model"] == m and z["step"] == k and z["plan"] == STUDY
        assert z["execution"] == hashof(implementation)
        print("Checked", b, m, k, len(z["rows"]), round(z["elapsed"], 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("validate", "execute"))
    p.add_argument("size", type=int, choices=a.rec.MODELS)
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    if args.mode == "validate":
        compare(args.size)
    else:
        execute(args.size, args.slot, args.parts)
