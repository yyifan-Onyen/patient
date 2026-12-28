"""Who would have said this? A frozen base model compares one reply under several patients.

The conversation and the clinician's line stay fixed. Only the case card in the system prompt changes. The posterior
of the true patient under a uniform prior is a bounded score that needs no judge and no additional training.
"""

import random

from ocd_bench.inference.worker import render
from ocd_bench.prompts import patient_messages
from ocd_bench.spec import template

STYLES = tuple(template()["styles"])
CONTRASTS = ("style", "case", "both")


def lineup(card, cards, contrast, seed):
    """The true patient first. "style" keeps the case and changes the manner of speaking, "case" does the reverse.

    With only one kind of alternative a policy could pass by learning one template per style or by reciting the case.
    """
    if contrast not in CONTRASTS:
        raise ValueError(contrast)
    out = [card]
    if contrast != "case":
        out += [dict(card, style=s) for s in STYLES if s != card["style"]]
    if contrast != "style":
        same = [
            p
            for p in sorted(cards)
            if p != card["patient_id"]
            and cards[p]["style"] == card["style"]
            and cards[p]["dimension"] == card["dimension"]
        ]
        out += [cards[p] for p in random.Random(f"{seed}:{card['patient_id']}").sample(same, len(STYLES) - 1)]
    return out


def contexts(tok, item, side, line):
    """Token ids of the same conversation held by each patient in the lineup."""
    return [
        tok.encode(
            render(tok, patient_messages(card, item["prefix"], item["line_" + side], "standard")),
            add_special_tokens=False,
        )
        for card in line
    ]


def loglik(model, prompts, replies, pad):
    """Matrix [prompt, reply] of summed reply log probabilities. Each prompt is encoded once."""
    import torch

    device = next(model.parameters()).device
    n, width = len(replies), max(map(len, replies))
    ids = torch.full((n, width), pad, device=device)
    mask = torch.zeros((n, width), dtype=torch.long, device=device)
    for i, r in enumerate(replies):
        ids[i, : len(r)] = torch.tensor(r, device=device)
        mask[i, : len(r)] = 1
    rows = []
    with torch.no_grad():
        for prompt in prompts:
            x = torch.tensor([prompt], device=device)
            head = model(input_ids=x, use_cache=True, logits_to_keep=1)
            cache = head.past_key_values
            cache.batch_repeat_interleave(n)
            full = torch.cat([torch.ones((n, len(prompt)), dtype=torch.long, device=device), mask], dim=1)
            tail = model(input_ids=ids, attention_mask=full, past_key_values=cache, use_cache=True)
            logits = torch.cat([head.logits.expand(n, -1, -1), tail.logits[:, :-1]], dim=1).float()
            token = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            rows.append((token * mask).sum(-1))
    return torch.stack(rows)


def posterior(model, prompts, replies, pad):
    """Probability of the first prompt's patient for each tokenized reply. An empty reply is uninformative."""
    keep = [i for i, r in enumerate(replies) if r]
    out = [1.0 / len(prompts)] * len(replies)
    if keep:
        scores = loglik(model, prompts, [replies[i] for i in keep], pad).softmax(0)[0].tolist()
        for i, s in zip(keep, scores, strict=True):
            out[i] = s
    return out
