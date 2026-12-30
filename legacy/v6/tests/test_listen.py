from contextlib import contextmanager
from types import SimpleNamespace

import torch

from analysis.listen import SHARE, divergence, hearing, listener, stack

PROMPTS = [[5, 1], [5, 2, 2], [5, 3], [5, 4, 4, 4]]


class Toy(torch.nn.Module):
    """Next-token scores from the mean of the tokens so far, with an adapter that can be turned off."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.base = torch.randn(8, 8, dtype=torch.double)
        self.lora = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.double))
        self.on = True

    @contextmanager
    def disable_adapter(self):
        self.on = False
        yield
        self.on = True

    def forward(self, ids, seen):
        x = torch.nn.functional.one_hot(ids, 8).double() * seen.unsqueeze(-1)
        state = x.cumsum(1) / seen.cumsum(1).clamp(min=1).unsqueeze(-1)
        return (state @ (self.base + (self.lora if self.on else 0))).log_softmax(-1)


class Plain:
    """The parts of the GRPO trainer that the penalty uses. Its own loss is zero."""

    def __init__(self, model):
        self.model, self._step, self._metrics = model, 0, dict(train=__import__("collections").defaultdict(list))
        self.accelerator = SimpleNamespace(unwrap_model=lambda m: m, backward=lambda x: x.backward())
        self.processing_class = SimpleNamespace(pad_token_id=0)

    def _get_per_token_logps_and_entropies(self, model, ids, seen, length):
        out = model(ids, seen)[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return out[:, -length:], None, None

    def _compute_loss(self, model, inputs):
        return torch.zeros(())

    def training_step(self, model, inputs, num_items_in_batch=None):
        self._step += 1
        return self._compute_loss(model, inputs)


def batch(rows):
    """Left-padded prompts and right-padded replies."""
    ids, seen = zip(*(stack([PROMPTS[m]], [], 0, "cpu") for m, _ in rows), strict=True)
    left = max(x.size(1) for x in ids)
    pad = lambda x: torch.nn.functional.pad(x, (left - x.size(1), 0))  # noqa: E731
    right = max(len(r) for _, r in rows)
    return dict(
        prompt_ids=torch.cat([pad(x) for x in ids]),
        prompt_mask=torch.cat([pad(x) for x in seen]),
        completion_ids=torch.tensor([r + [0] * (right - len(r)) for _, r in rows]),
        completion_mask=torch.tensor([[1] * len(r) + [0] * (right - len(r)) for _, r in rows]),
        num_items_in_batch=torch.tensor(float(sum(len(r) for _, r in rows))),
    )


def gradient(chunk, rows, weight=1.0, steps=1):
    model = Toy()
    trainer = listener(Plain)(model)
    trainer.manners = {tuple(p): PROMPTS for p in PROMPTS}
    trainer.weight, trainer.chunk = weight, chunk
    for _ in range(steps):
        trainer.training_step(model, batch(rows))
    return model, trainer


ROWS = [(0, [6, 7, 1]), (1, [2, 6]), (2, [7]), (3, [1, 1, 6, 2])]


def test_a_change_that_all_manners_share_is_free():
    before = torch.tensor([-20.0, -25.0, -22.0, -30.0])
    kl, push = divergence(before, before + 13.0)
    assert abs(kl) < 1e-6 and push.abs().max() < 1e-6
    kl, push = divergence(before, torch.full((4,), -20.0))  # a policy that ignores the manner
    assert kl > 0.5 and push[0] < 0 < push[3]  # raise the reply under its manner, lower it under the others
    assert abs(push.sum()) < 1e-6


def test_the_penalty_is_the_divergence_of_the_listeners_and_both_ways_to_compute_it_agree():
    model, trainer = gradient(4, ROWS)
    ids, seen = stack(PROMPTS, ROWS[0][1], 0, "cpu")
    said = lambda: trainer._get_per_token_logps_and_entropies(model, ids, seen, 3)[0].sum(-1)  # noqa: E731
    with model.disable_adapter():
        before = said().detach()
    want = torch.autograd.grad(4 / 10 * divergence(before, said())[0], model.lora)[0]
    assert torch.allclose(model.lora.grad.float(), want.float(), atol=1e-6)  # one of four replies, ten tokens
    split, _ = gradient(1, ROWS)
    assert torch.allclose(split.lora.grad, model.lora.grad, atol=1e-6)
    kl = trainer._metrics["train"]["listener/kl"]
    assert len(kl) == 1 and kl[0] > 0


def test_one_reply_in_four_is_used_with_any_microbatch():
    _, whole = gradient(4, ROWS, steps=4)
    _, single = gradient(1, ROWS[:1], steps=2 * SHARE)
    assert len(whole._metrics["train"]["listener/kl"]) == 4  # a different reply in every microbatch
    assert len(set(whole._metrics["train"]["listener/kl"])) == 4
    assert len(single._metrics["train"]["listener/kl"]) == 2


def test_the_trainer_learns_how_a_prompt_reads_in_the_other_manners(monkeypatch):
    from analysis import listen

    monkeypatch.setattr(listen, "PAIRS", 1)
    monkeypatch.setattr(listen, "lineup", lambda card, cards, contrast, seed: [contrast, "x"])
    monkeypatch.setattr(listen, "contexts", lambda tok, item, side, line: [[item["n"], side, m] for m in line])
    cards, items = {"p": {}}, [dict(patient_id="p", n=n) for n in (1, 2)]
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=1), processing_class=None)
    build = hearing(lambda *a: lambda prompts, trainer: ("sampled", prompts), 3.0, 1)
    assert build(cards, items, "vanilla", 7, None)(["q"], trainer) == ("sampled", ["q"])
    assert trainer.weight == 3.0 and trainer.chunk == 1
    assert set(trainer.manners) == {(2, "a", "style"), (2, "b", "style")}
    assert trainer.manners[(2, "a", "style")] == [[2, "a", "style"], [2, "a", "x"]]
