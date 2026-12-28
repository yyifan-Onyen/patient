import math

import pytest
import torch

from ocd_bench import bench
from patientrsi import speaker, traits
from patientrsi.online import SPEAKER, credit, prompt_order, target
from patientrsi.protocol import CONFIG, K


@pytest.fixture(scope="module")
def cards():
    return bench.load(CONFIG, "train")[0]


@pytest.mark.parametrize("contrast,size", [("style", 4), ("case", 4), ("both", 7)])
def test_lineup_changes_one_thing_at_a_time(cards, contrast, size):
    for pid in sorted(cards)[:40]:
        me = cards[pid]
        line = speaker.lineup(me, cards, contrast, 1)
        assert len(line) == size and line[0] == me
        assert line == speaker.lineup(me, cards, contrast, 1)
        for other in line[1:]:
            manner = other["style"] != me["style"]
            case = other["facts"] != me["facts"]
            assert manner != case  # exactly one of the two differs
        assert len({(c["patient_id"], c["style"]) for c in line}) == size
    with pytest.raises(ValueError):
        speaker.lineup(me, cards, "person", 1)


def reward(method, item, m, faithful, s):
    r = dict(m_a=m[:K], m_b=m[K:], replies_a=list(range(K)), replies_b=list(range(K, 2 * K)), faithful=faithful)
    replies = [dict(side="a" if i < K else "b") for i in range(2 * K)]
    return credit(method, item, r, replies, speaker=s)


def test_speaker_only_orders_replies_that_react():
    item = dict(family="R5", base_family="R5", pole=None)
    m = [1, 0] * K
    s = [i / (2 * K) for i in range(2 * K)]
    ok = [i != 0 for i in range(2 * K)]
    out = reward("cross", item, m, ok, s)
    hit = [target(item, "a" if i < K else "b", v) for i, v in enumerate(m)]
    assert out[0] == 0.0  # a case error earns nothing
    for i in range(1, 2 * K):
        assert out[i] == pytest.approx(hit[i] * (1 + s[i]) / 2)
    assert min(o for o, h, f in zip(out, hit, ok, strict=True) if h and f) >= 0.5
    assert max(o for o, h in zip(out, hit, strict=True) if not h) == 0.0
    assert reward("vanilla", item, m, ok, None) == [h * f for h, f in zip(hit, ok, strict=True)]
    assert reward("cross_add", item, m, ok, s)[1] == pytest.approx((hit[1] + s[1]) / 2)


def test_same_prompts_as_vanilla():
    items = [dict(item_id=f"x{i}") for i in range(16)]
    assert all(prompt_order(items, m) == prompt_order(items, "vanilla") for m in (*SPEAKER, "vanilla_kl"))


class Toy(torch.nn.Module):
    """Next-token logits depend on the running sum of all visible tokens, so the cache must carry the prompt."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(50, 11, generator=torch.Generator().manual_seed(0)))

    def forward(self, input_ids, past_key_values=None, attention_mask=None, use_cache=True, logits_to_keep=0):
        class Cache:
            def __init__(self, x):
                self.x = x

            def batch_repeat_interleave(self, n):
                self.x = self.x.repeat_interleave(n, 0)

        start = past_key_values.x if past_key_values else torch.zeros(len(input_ids), 1, dtype=torch.long)
        total = start + input_ids.cumsum(1)
        logits = self.w[total % 50][:, -logits_to_keep:]
        return type("Out", (), dict(logits=logits, past_key_values=Cache(total[:, -1:])))()


def test_loglik_matches_direct_scoring():
    model, prompts, replies = Toy(), [[1, 2, 3], [4, 5]], [[6, 7, 8], [9], [2, 2]]
    table = speaker.loglik(model, prompts, replies, 0)
    for i, p in enumerate(prompts):
        for j, r in enumerate(replies):
            x = torch.tensor([p + r])
            lp = model(x).logits[0].log_softmax(-1)
            direct = sum(lp[len(p) - 1 + k, t] for k, t in enumerate(r))
            assert table[i, j].item() == pytest.approx(direct.item(), abs=1e-4)
    post = speaker.posterior(model, prompts, [[6], []], 0)
    assert post[1] == 0.5 and 0 < post[0] < 1 and not math.isnan(post[0])


def test_trait_questions_hide_the_answer(cards):
    me = cards[sorted(cards)[0]]
    golds = [traits.manner(me, "Hi?", "Yes.", str(i))[1] for i in range(60)]
    assert set(golds) == set(traits.LETTERS)
    q, gold = traits.case(me, cards, "Yes.", "k")
    assert q.count("Patient ") == 4 and traits.summary(me) in q
    assert q.split(f"Patient {gold}: ")[1].startswith(traits.summary(me))
    assert me["profile"]["name"] not in q
