"""Device-capacity study for the predeclared transfer block only.

A separate evaluator requests less space for its paged KV cache while
leaving the registered estimator, prompts, batching, seeds, samplers,
adapters, lengths, metadata and files in place. Validate against completed
development replay before collecting any transfer samples. No training,
no changes to a shared setting or to the original evaluation classes.
"""

import argparse
import itertools
import json
import os
import time
from collections import Counter

from . import assessment, forms, freeze
from .grid import experiment
from .response_study import device
from .results import record_path
from .sample import OUT, model, seed

BASE = OUT / "transfer-room"
FRACTIONS = {4: 0.38, 8: 0.44}
PILOT = (
    ("frozen/base", "main"),
    ("base/paired", "main"),
    ("recall/vanilla", "main"),
    ("recall/paired", "paraphrase"),
    ("base/paired", "free"),
)
WATCH = ("idx", "k", "seed", "text", "finish", "prompt_tokens", "tokens")


def definition():
    return dict(
        registry=freeze.hashof(freeze.design()),
        program=assessment.identity(__file__),
        evaluator=assessment.identity(assessment.__file__),
        supplement=assessment.identity(forms.__file__),
        capacity={str(b): v for b, v in FRACTIONS.items()},
        check=list(map(list, PILOT)),
        split="dev",
        fixed=[27, 128, assessment.K],
        maximum_batches=2,  # Include the same batch boundaries in the replay.
        fields=list(WATCH),
        phase="transfer only, each adapter query bound to the primary lock",
    )


def registration():
    d = definition()
    freeze.commit(BASE / "protocol.json", d)
    print("Transfer memory", freeze.hashof(d), flush=True)
    return d


class Compact(forms.Supplement):
    """The sampling method is inherited unchanged from Evaluator."""

    def __init__(self, b):
        from transformers import AutoTokenizer
        from vllm import LLM

        assert os.environ["CUDA_VISIBLE_DEVICES"] in ("4", "5")
        assert not hasattr(self, "engine")
        self.b = b
        self.host = device(b)
        self.gpu = self.host["uuid"]
        self.tok = AutoTokenizer.from_pretrained(model(b))
        self.engine = LLM(
            model=model(b),
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=32,
            max_model_len=1024,
            max_num_seqs=256,
            gpu_memory_utilization=FRACTIONS[b],
            disable_log_stats=True,
            generation_config="vllm",
            seed=20,
        )
        self.requests = {}
        assert type(self).decode is assessment.Evaluator.decode
        assert type(self).run is assessment.Evaluator.run


def pilot(b, spec):
    calc = Compact(b)
    checks = []
    for method, condition in PILOT:
        e = experiment(b, method, 27)
        record = record_path(*e.args("dev", condition))
        ref = freeze.load(record.with_suffix(".json"))
        assert ref["weights"] == assessment.weights(e.name) and ref["k"] == assessment.K
        assert ref["trial"] == 27 and ref["temperature"] == 0.7
        pop = assessment.population("dev", condition)
        cols = [assessment.input_text(r, e.mode, condition) for r in pop[:256]]
        with record.open() as f:
            items = [json.loads(x) for x in itertools.islice(f, len(cols) * assessment.K)]
        generated = []
        for offset in range(0, len(cols), 128):
            batch = [
                (v, seed("samples", "dev", 27, i, k))
                for i, v in enumerate(cols[offset : offset + 128], offset)
                for k in range(assessment.K)
            ]
            records = calc.decode(e.name, batch, ref["limit"])
            for j, ((_, s), res) in enumerate(zip(batch, records, strict=True)):
                generated.append(dict(res, idx=offset + j // assessment.K, k=j % assessment.K, seed=s))
        deviations = Counter()
        for left, right in zip(items, generated, strict=True):
            deviations.update(f for f in WATCH if left[f] != right[f])
        digests = [freeze.hashof([[r[k] for k in WATCH] for r in group]) for group in (items, generated)]
        assert bool(deviations) == (digests[0] != digests[1])
        print(b, method, condition, len(items), dict(deviations), flush=True)
        checks.append(
            dict(
                method=method,
                condition=condition,
                n=len(items),
                digests=digests,
                deviation=dict(deviations),
                reference=assessment.identity(str(record)),
            )
        )
    result = dict(study=freeze.hashof(spec), gpu=calc.gpu, checks=checks, size=b)
    freeze.commit(BASE / f"validation-{b}-{calc.gpu}.json", result)
    print("Calibration", freeze.hashof(result), flush=True)


def collect(b, spec, selections, span):
    doc = freeze.validate(b, "transfer")
    gpu = device(b)["uuid"]
    proof = freeze.load(BASE / f"validation-{b}-{gpu}.json")
    assert proof["study"] == freeze.hashof(spec) and proof["size"] == b and proof["gpu"] == gpu
    assert len(proof["checks"]) == len(PILOT)
    assert all(x["n"] and not x["deviation"] for x in proof["checks"])
    draws = [(e, c) for (e, c) in freeze.jobs(b, "transfer") if c in selections]
    start, end = span
    chosen = draws[start:end]
    assert 0 <= start < end and chosen
    args = [e.args("test", c) for e, c in chosen]
    manifest = dict(calibration=freeze.hashof(proof), core=freeze.hashof(doc), tasks=args, gpu=gpu)
    tag = freeze.hashof(manifest)
    freeze.commit(BASE / f"list-{b}-{tag}.json", manifest)
    engine = None
    started = time.monotonic()
    for j, x in enumerate(args, 1):
        if engine is None:
            engine = Compact(b)
        print(j, len(args), x, flush=True)
        engine.run(*x)
    files = [record_path(*x) for x in args]
    finished = dict(manifest=tag, files=freeze.fingerprint(files))
    freeze.commit(BASE / f"done-{b}-{tag}.json", finished)
    print("Batch finished", b, tag, round(time.monotonic() - started, 1))
    if all(record_path(*e.args("test", c)).is_file() for e, c in freeze.jobs(b, "transfer")):
        freeze.commit(freeze.complete(b, "transfer"), freeze.receipt(b, "transfer"))
        print("Completed registered transfer block", b)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register", "check", "run"))
    p.add_argument("size", type=int, nargs="?", choices=(4, 8))
    p.add_argument(
        "--conditions",
        choices=(*freeze.TRANSFER, "free", "probe", "clarify"),
        nargs="+",
        default=(*freeze.TRANSFER, "free", "probe", "clarify"),
    )
    p.add_argument("--span", nargs=2, type=int, default=(0, 1000))
    a = p.parse_args()
    plan = registration()
    if a.phase != "register":
        freeze.attest(str(a.size))
        if a.phase == "check":
            pilot(a.size, plan)
        else:
            collect(a.size, plan, a.conditions, a.span)
