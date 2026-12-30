"""s(y) of the identity reward: would this reply sound as natural from another patient?

The conversation and the clinician's line stay fixed and only the case card changes. The posterior of the true patient
under the frozen base policy, with a uniform prior, needs no judge and no training.
"""

import random

import torch

from ocd_bench.inference.worker import render
from ocd_bench.prompts import patient_messages
from ocd_bench.spec import template

STYLES = tuple(template()["styles"])
BETA = 5.0
CONTEXTS = 4  # read at a time, to fit next to the trainer and its judge


def lineup(card, cards, seed):
    """Seven cards, the true one first: three with another manner of speaking and three other patients who share it."""
    others = [
        p
        for p in sorted(cards)
        if p != card["patient_id"] and cards[p]["style"] == card["style"] and cards[p]["dimension"] == card["dimension"]
    ]
    picked = random.Random(f"{seed}:{card['patient_id']}").sample(others, len(STYLES) - 1)
    return [card, *(dict(card, style=s) for s in STYLES if s != card["style"]), *(cards[p] for p in picked)]


def prompts(tok, item, side, line):
    """Token ids of the same conversation held by each patient of the lineup."""
    return [
        tok.encode(
            render(tok, patient_messages(card, item["prefix"], item["line_" + side], "standard")),
            add_special_tokens=False,
        )
        for card in line
    ]


@torch.no_grad()
def loglik(model, contexts, replies, pad):
    """Matrix [context, reply] of summed log-likelihoods. Each context is encoded once."""
    device = next(model.parameters()).device
    m, n = len(contexts), len(replies)
    left, width = max(map(len, contexts)), max(map(len, replies))
    head, seen = torch.full((m, left), pad, device=device), torch.zeros((m, left), dtype=torch.long, device=device)
    for i, c in enumerate(contexts):
        head[i, left - len(c) :] = torch.tensor(c, device=device)
        seen[i, left - len(c) :] = 1
    ids, mask = torch.full((n, width), pad, device=device), torch.zeros((n, width), dtype=torch.long, device=device)
    for i, r in enumerate(replies):
        ids[i, : len(r)] = torch.tensor(r, device=device)
        mask[i, : len(r)] = 1
    first = model(
        input_ids=head,
        attention_mask=seen,
        position_ids=(seen.cumsum(1) - 1).clamp(min=0),
        use_cache=True,
        logits_to_keep=1,
    )
    cache = first.past_key_values
    cache.batch_repeat_interleave(n)
    ids, mask = ids.repeat(m, 1), mask.repeat(m, 1)
    tail = model(
        input_ids=ids,
        attention_mask=torch.cat([seen.repeat_interleave(n, 0), mask], dim=1),
        position_ids=seen.sum(1).repeat_interleave(n).unsqueeze(1) + torch.arange(width, device=device),
        past_key_values=cache,
        use_cache=True,
    )
    logits = torch.cat([first.logits.repeat_interleave(n, 0), tail.logits[:, :-1]], dim=1).float()
    token = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return (token * mask).sum(-1).view(m, n)


def posterior(model, contexts, replies, pad, beta=BETA):
    """s(y) for each tokenized reply. An empty reply says nothing about its speaker."""
    keep = [i for i, r in enumerate(replies) if r]
    out = [1.0 / len(contexts)] * len(replies)
    if keep:
        read = [replies[i] for i in keep]
        parts = [contexts[i : i + CONTEXTS] for i in range(0, len(contexts), CONTEXTS)]
        total = torch.cat([loglik(model, part, read, pad) for part in parts])
        mean = total / total.new_tensor([len(r) for r in read])
        for i, s in zip(keep, (beta * mean).softmax(0)[0].tolist(), strict=True):
            out[i] = s
    return out
