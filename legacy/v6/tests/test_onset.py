"""Likelihoods of the first tokens of a reply, on a small random model."""

import pytest
import torch
from test_cross import tiny

from analysis.information import measures
from analysis.onset import CUTS, WHOLE, at, running
from patientrsi import speaker


def test_every_cut_matches_direct_scoring_and_the_last_one_the_whole_reply():
    model, prompt = tiny(), [1, 2, 3, 9, 4]
    replies = [[6, 7, 8, 5, 4], [9], [2, 2, 3]]
    got = running(model, prompt, replies, 0)
    assert got.shape == (3, len(CUTS) + 1)
    for j, r in enumerate(replies):
        lp = model(torch.tensor([prompt + r])).logits[0].log_softmax(-1)
        for i, cut in enumerate((*CUTS, 99)):
            direct = sum(lp[len(prompt) - 1 + k, t].item() for k, t in enumerate(r[:cut]))
            assert got[j, i].item() == pytest.approx(direct, abs=1e-4)
    whole = speaker.loglik(model, [prompt], replies, 0)[0]
    assert torch.allclose(got[:, -1], whole, atol=1e-4)


def test_a_cut_gives_the_scores_of_the_information_measure():
    n = len(CUTS)
    scores = [{f"{m}|{s}": [-float(i)] * n + [-2.0 * i] for i, m in enumerate("wxyz") for s in "ab"}]
    assert at(scores, 1)[0]["x|a"] == -1 and at(scores, WHOLE)[0]["x|a"] == -2
    reply = [dict(context="dev-001-R1-1", manner=m, side="a", tokens=[1]) for m in "wxyz"]
    first, last = (measures(reply, at(scores * 4, c))[0]["voice"] for c in (1, WHOLE))
    assert 0 < first < last
