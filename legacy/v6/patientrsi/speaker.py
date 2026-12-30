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
EVIDENCE = 5.0  # tokens; fixed on training replies against an independent reader (experiment record 2026-12-28)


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
    """Matrix [prompt, reply] of summed reply log probabilities. Prompts are encoded once, as one left-padded batch."""
    import torch

    device = next(model.parameters()).device
    m, n = len(prompts), len(replies)
    left, width = max(map(len, prompts)), max(map(len, replies))
    head = torch.full((m, left), pad, device=device)
    seen = torch.zeros((m, left), dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        head[i, left - len(p) :] = torch.tensor(p, device=device)
        seen[i, left - len(p) :] = 1
    ids = torch.full((n, width), pad, device=device)
    mask = torch.zeros((n, width), dtype=torch.long, device=device)
    for i, r in enumerate(replies):
        ids[i, : len(r)] = torch.tensor(r, device=device)
        mask[i, : len(r)] = 1
    with torch.no_grad():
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
        start = seen.sum(1).repeat_interleave(n).unsqueeze(1)
        tail = model(
            input_ids=ids,
            attention_mask=torch.cat([seen.repeat_interleave(n, 0), mask], dim=1),
            position_ids=start + torch.arange(width, device=device),
            past_key_values=cache,
            use_cache=True,
        )
        logits = torch.cat([first.logits.repeat_interleave(n, 0), tail.logits[:, :-1]], dim=1).float()
        token = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        return (token * mask).sum(-1).view(m, n)


def posterior(model, prompts, replies, pad, evidence=EVIDENCE):
    """Probability of the first prompt's patient for each tokenized reply. An empty reply is uninformative.

    ``evidence`` counts every reply as that many tokens, so a longer reply is not surer of its speaker merely by being
    longer. None keeps the summed log-likelihood.
    """
    keep = [i for i, r in enumerate(replies) if r]
    out = [1.0 / len(prompts)] * len(replies)
    if keep:
        scores = loglik(model, prompts, [replies[i] for i in keep], pad)
        if evidence is not None:
            scores = scores * evidence / scores.new_tensor([len(replies[i]) for i in keep])
        for i, s in zip(keep, scores.softmax(0)[0].tolist(), strict=True):
            out[i] = s
    return out
