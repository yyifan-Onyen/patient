"""Does the trained policy still read the manner? The states of the network right before it starts to reply.

The design of ``analysis.information``: each context is seen with four manners and two clinician lines. We take the
state of every layer at the last token of the prompt, from which the first token of the reply is predicted. No reply is
drawn. In each layer

    manner  mean variance between the four manners of a context and line, as a share of all variance in that layer
    line    the same between the two lines of a context and manner
    probe   how often the nearest of four mean directions names the manner, on cases that did not form the directions

A manner that the policy no longer reads would leave no probe. A manner that it reads but does not use leaves the
probe and loses variance.

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.inside score acl21/base acl21/vanilla-20261207
    $OCD_PY -m analysis.inside report
"""

import argparse
import json
from statistics import mean

from ocd_bench.store import cached
from patientrsi import evaluate
from patientrsi.protocol import BASE

from .cross import EIGHT, FOUR, OLD, RUNS
from .information import FOLDER, KINDS, rows_of
from .sessions import adapter

FOLDS = 6


def states(model, tok, rows):
    """[row, layer, width] states at the last prompt token."""
    import torch

    out = []
    for n, r in enumerate(rows):
        ids = tok.encode(evaluate.render(tok, r["messages"]), add_special_tokens=False)
        with torch.no_grad():
            got = model(input_ids=torch.tensor([ids], device=model.device), output_hidden_states=True, logits_to_keep=1)
        out.append(torch.stack([h[0, -1].float() for h in got.hidden_states]))
        if n % 384 == 0:
            print(n, len(rows), flush=True)
    return torch.stack(out)


def measure(x, rows, folds=FOLDS):
    """Per layer the share of manner and line in the variance, and the accuracy of the probe. x: [row, layer, width]."""
    import torch

    contexts = sorted({r["context"] for r in rows})
    manners, sides = sorted({r["manner"] for r in rows}), sorted({r["side"] for r in rows})
    at = {(r["context"], r["side"], r["manner"]): i for i, r in enumerate(rows)}
    order = [at[c, s, m] for c in contexts for s in sides for m in manners]
    y = x[order].view(len(contexts), len(sides), len(manners), *x.shape[1:]).double()
    total = (y - y.mean((0, 1, 2))).pow(2).sum(-1).mean((0, 1, 2))
    manner = y.var(2).sum(-1).mean((0, 1)) / total
    line = y.var(1).sum(-1).mean((0, 1)) / total
    # The nearest mean direction, by cosine, in folds of cases.
    d = y - y.mean(2, keepdim=True)
    cases = sorted({c.split("-R")[0] for c in contexts})
    fold = torch.tensor([cases.index(c.split("-R")[0]) % folds for c in contexts])
    right = torch.zeros(x.shape[1], dtype=torch.double)
    for f in range(folds):
        test = fold == f
        center = torch.nn.functional.normalize(d[~test].mean((0, 1)), dim=-1)  # [manner, layer, width]
        score = torch.einsum("csmlw,klw->csmlk", torch.nn.functional.normalize(d[test], dim=-1), center)
        hit = score.argmax(-1) == torch.arange(len(manners), device=x.device)[None, None, :, None]
        right += hit.double().mean((1, 2)).sum(0).cpu()
    return dict(manner=manner.tolist(), line=line.tolist(), probe=(right / len(contexts)).tolist())


def score(full, kind, model, tok):
    rows = rows_of(kind)
    path = FOLDER / f"{full.replace('/', '--')}-{kind}-inside.json"
    prompts = [r["messages"] for r in rows]
    return cached(path, [full, kind, prompts], lambda: measure(states(model, tok, rows), rows))


def found(full, kind):
    run = EIGHT if full.startswith(EIGHT) else FOUR
    path = RUNS / run / "information" / f"{full.replace('/', '--')}-{kind}-inside.json"
    return json.loads(path.read_text())["result"] if path.exists() else None


def report():
    out = {}
    for folder in (OLD, EIGHT):
        for kind in KINDS:
            for name in (
                "base",
                *(f"{a}-{s}" for a in ("vanilla", "dpo", "sft") for s in (20261207, 20261208, 20261209)),
            ):
                if not (got := found(f"{folder}/{name}", kind)):
                    continue
                out[f"{folder}/{name}/{kind}"] = got
                n = len(got["probe"])
                late = range(2 * n // 3, n)
                cells = " ".join(f"{k} {100 * mean(got[k][i] for i in late):5.1f}" for k in ("manner", "line", "probe"))
                print(f"{folder}/{name:18s} {kind:8s} last third of the layers: {cells}")
    (RUNS / FOUR / "information" / "inside.json").write_text(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "report"))
    p.add_argument("names", nargs="*", help="RUN/POLICY")
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    args = p.parse_args()
    if args.stage == "report":
        return report()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    for full in args.names:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
        if folder := adapter(full):
            model = PeftModel.from_pretrained(model, str(folder))
        model.eval()
        for kind in args.kinds:
            score(full, kind, model, tok)
        print(full, "done", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
