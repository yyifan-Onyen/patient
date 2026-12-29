"""How much do the first k tokens of a reply tell about the manner? Shorter replies cannot explain a gap at equal k.

The same replies, prompts and definitions as ``analysis.information``, but every likelihood is kept after 1, 2, 4, ...
tokens. A reply that ends earlier counts whole, with its end. The last entry is the whole reply, so this run also gives
the scores of ``analysis.information`` where they are missing.

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=4 $OCD_PY -m analysis.onset score acl21/base acl21/vanilla-20261207
    $OCD_PY -m analysis.onset report
"""

import argparse
import json

from ocd_bench.store import cached
from patientrsi import evaluate
from patientrsi.protocol import BASE, SEEDS

from .cross import EIGHT, FOUR, OLD, RUNS
from .information import FOLDER, measures, needed, rows_of, sample, summary
from .sessions import adapter

CUTS = (1, 2, 4, 8, 16, 32, 64)
WHOLE = "whole"
POLICIES = {
    "4B": {"Untrained": [f"{OLD}/base"], "Vanilla GRPO": [f"{OLD}/vanilla-{s}" for s in SEEDS]},
    "8B": {"Untrained": [f"{EIGHT}/base"], "Vanilla GRPO": [f"{EIGHT}/vanilla-{s}" for s in SEEDS]},
}


def running(model, prompt, replies, pad):
    """[reply, cut] log likelihood of the first tokens of each reply after one prompt, in nats, and of all of it."""
    import torch

    device = next(model.parameters()).device
    width = max(map(len, replies))
    ids = torch.full((len(replies), width), pad, device=device)
    mask = torch.zeros((len(replies), width), device=device)
    for i, r in enumerate(replies):
        ids[i, : len(r)] = torch.tensor(r, device=device)
        mask[i, : len(r)] = 1
    with torch.no_grad():
        first = model(input_ids=torch.tensor([prompt], device=device), use_cache=True, logits_to_keep=1)
        cache = first.past_key_values
        cache.batch_repeat_interleave(len(replies))
        seen = torch.cat([torch.ones(len(replies), len(prompt), device=device), mask], dim=1).long()
        place = len(prompt) + torch.arange(width, device=device).expand(len(replies), -1)
        tail = model(input_ids=ids, attention_mask=seen, position_ids=place, past_key_values=cache, use_cache=True)
        logits = torch.cat([first.logits.expand(len(replies), -1, -1), tail.logits[:, :-1]], dim=1).float()
        token = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        total = (token * mask).cumsum(-1)
    return total[:, [min(c, width) - 1 for c in (*CUTS, width)]]


def score(full, kind, model, tok):
    rows, replies = rows_of(kind), sample(full, kind, None)

    def compute():
        out, by = [{} for _ in replies], {}
        for i, r in enumerate(replies):
            by.setdefault(r["context"], []).append(i)
        for n, r in enumerate(rows):
            mine = by[r["context"]]
            pick = [mine[j] for j in needed([replies[i] for i in mine], r["manner"], r["side"])]
            prompt = tok.encode(evaluate.render(tok, r["messages"]), add_special_tokens=False)
            got = running(model, prompt, [replies[i]["tokens"] for i in pick], tok.pad_token_id).tolist()
            for i, x in zip(pick, got, strict=True):
                out[i][f"{r['manner']}|{r['side']}"] = x
            if n % 384 == 0:
                print(full, kind, n, len(rows), flush=True)
        return out

    stem = f"{full.replace('/', '--')}-{kind}"
    got = cached(FOLDER / f"{stem}-onset.json", [full, kind, replies, CUTS], compute)
    if not (FOLDER / f"{stem}-scores.json").exists():
        cached(FOLDER / f"{stem}-scores.json", [full, kind, replies], lambda: at(got, WHOLE))
    return got


def at(scores, cut):
    """The scores of ``analysis.information`` for the first ``cut`` tokens."""
    i = [*CUTS, WHOLE].index(cut)
    return [{k: v[i] for k, v in s.items()} for s in scores]


def curve(full, kind):
    """Cut -> summary of one policy, or None if it is not scored yet."""
    run = EIGHT if full.startswith(EIGHT) else FOUR
    stem = RUNS / run / "information" / f"{full.replace('/', '--')}-{kind}"
    path = stem.with_name(f"{stem.name}-onset.json")
    if not path.exists():
        return None
    replies = json.loads(stem.with_name(f"{stem.name}-replies.json").read_text())["result"]
    scores = json.loads(path.read_text())["result"]
    return {c: summary(measures(replies, at(scores, c))) for c in (*CUTS, WHOLE)}


def report():
    out = {}
    for size, rows in POLICIES.items():
        for kind in ("trained", "new"):
            for names in rows.values():
                for full in names:
                    if got := curve(full, kind):
                        out[f"{size}/{kind}/{full}"] = got
                        cells = [f"{got[c]['voice']['mean']:.2f}/{got[c]['reaction']['mean']:.2f}" for c in got]
                        print(f"{size} {kind:8s} {full:26s} manner/line after {CUTS}, whole:", " ".join(cells))
    (RUNS / FOUR / "information" / "onset.json").write_text(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "report"))
    p.add_argument("names", nargs="*", help="RUN/POLICY")
    p.add_argument("--kinds", nargs="+", choices=("trained", "new", "note"), default=["trained", "new"])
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
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
