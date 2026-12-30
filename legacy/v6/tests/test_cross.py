import json
import math
import random
from fractions import Fraction

import pytest
import torch

from ocd_bench import bench
from patientrsi import speaker, traits
from patientrsi.online import PRIORITY, SPEAKER, credit, prompt_order, target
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
    assert reward("added", item, m, ok, s)[1] == pytest.approx((hit[1] + s[1]) / 2)


def test_reacting_always_comes_first():
    """No faithful reply at the full target is pushed down while another reply in its group falls short."""
    rng = random.Random(0)
    for _ in range(4000):
        levels = [rng.choice([0, 0.5, 1]) for _ in range(K)]
        levels[0], levels[1] = 1, rng.choice([0, 0.5])
        s = [rng.random() ** rng.choice([0.05, 1, 20]) for _ in range(K)]
        r = [t * (1 + PRIORITY * x) / (1 + PRIORITY) for t, x in zip(levels, s, strict=True)]
        assert min(x for x, t in zip(r, levels, strict=True) if t == 1) >= sum(r) / K - 1e-12


def test_largest_weight_that_keeps_the_order():
    """The worst case is a full-target reply with s = 0 beside K - 2 full and one half-target reply, all with s = 1."""

    def advantage(weight):
        return 1 - (1 + (K - 2) * (1 + weight) + (1 + weight) / 2) / K

    assert advantage(Fraction(1, 2 * K - 3)) == 0
    assert advantage(Fraction(1, 2 * K - 4)) < 0
    assert advantage(Fraction(1, 2 * K - 1)) > 0
    assert PRIORITY == 1 / (2 * K - 1)  # inside the bound, with a small margin


def test_weights():
    item = dict(family="R5", base_family="R5", pole=None)
    s = [i / (2 * K) for i in range(2 * K)]
    out = reward("ranked", item, [1] * K + [0] * K, [True] * 2 * K, s)
    assert out == pytest.approx([(1 + PRIORITY * x) / (1 + PRIORITY) for x in s])


def test_same_prompts_as_vanilla():
    items = [dict(item_id=f"x{i}") for i in range(16)]
    assert all(prompt_order(items, m) == prompt_order(items, "vanilla") for m in (*SPEAKER, "vanilla_kl"))


def tiny():
    """A small random Qwen3, so padding, positions and the cache behave as in the real scorer."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    size = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, head_dim=8)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=50, num_key_value_heads=2, **size)).eval()


def test_loglik_matches_direct_scoring():
    model, prompts, replies = tiny(), [[1, 2, 3, 9, 4], [4, 5]], [[6, 7, 8], [9], [2, 2]]
    table = speaker.loglik(model, prompts, replies, 0)
    for i, p in enumerate(prompts):
        for j, r in enumerate(replies):
            x = torch.tensor([p + r])
            lp = model(x).logits[0].log_softmax(-1)
            direct = sum(lp[len(p) - 1 + k, t] for k, t in enumerate(r))
            assert table[i, j].item() == pytest.approx(direct.item(), abs=1e-4)
    even = speaker.posterior(model, prompts, replies, 0, evidence=5.0)
    for j, r in enumerate(replies):
        assert even[j] == pytest.approx((5 * table[:, j] / len(r)).softmax(0)[0].item(), abs=1e-5)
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


def test_joint_needs_reaction_case_and_both_recognitions(tmp_path, monkeypatch):
    from analysis import cross
    from ocd_bench.spec import FAMILIES, NULL

    full = {}
    for f in FAMILIES:
        item = dict(family=f, base_family=f, pole=None)
        for side in "ab":
            full[f, side] = next(m for m in range(-1, 3) if target(item, side, m) == 1)
    records, rows = [], []
    for p in ("p1", "p2"):
        for f in FAMILIES:
            i = f"{p}-{f}"
            m = dict(m_a=[full[f, "a"]] * K, m_b=[full[f, "b"]] * K)
            records.append(
                dict(item_id=i, patient_id=p, family=f, base_family=f, audited=[2, K + 1], faithful=[True, True], **m)
            )
            rows += [dict(item=i, side=s, patient=p, family=f, manner=True, case=True) for s in "ab"]
    records.append(records[0] | dict(item_id="null", family=NULL))
    folder = tmp_path / "run/evaluation/dev/x/core" / cross.READER
    folder.mkdir(parents=True)
    monkeypatch.setattr(cross, "RUNS", tmp_path)

    def value():
        (folder / "record-0000.json").write_text(json.dumps(dict(result=dict(records=records))))
        return cross.joint("run", "x", "dev", rows)

    cells = 2 * len(FAMILIES)
    assert value()[:2] == (1, {"p1": 1, "p2": 1})
    rows[0]["manner"] = False  # p1, first family, line a
    rows[-1]["case"] = False  # p2, last family, line b
    records[1]["faithful"] = [False, True]
    score, by, lines = value()
    assert lines[f"{FAMILIES[0]}a"] == 0.5 and len(lines) == cells
    assert score == pytest.approx(1 - 3 / (2 * cells))
    assert by == pytest.approx({"p1": 1 - 2 / cells, "p2": 1 - 1 / cells})


def test_gate_follows_the_goal():
    from analysis.cross import gate

    def report(da=0.0, joint=0.1, low=0.02, f=0.01, copy=0.1):
        pair = {k: dict(delta=v, ci=[v - 0.08, v + 0.08]) for k, v in dict(DA=da, manner=0.1, case=0.1).items()}
        pair["joint"] = dict(delta=joint, ci=[low, 0.2])
        stats = [{k: dict(mean=v) for k, v in dict(F=0.05 + x, copy=y).items()} for x, y in ((f, copy), (0, 0.3))]
        return {"4B/staged": dict(stats=stats[0]), "4B/vanilla": dict(stats=stats[1]), "4B/ours-vanilla": pair}

    assert gate(report(), "4B")["proceed"] and gate(report(), "4B")["significant"]
    assert gate(report(low=-0.01), "4B")["proceed"] and not gate(report(low=-0.01), "4B")["significant"]
    assert gate(report(da=-0.019), "4B")["proceed"]
    for bad in (dict(da=-0.021), dict(joint=-0.01), dict(f=0.03), dict(copy=0.3)):
        assert not gate(report(**bad), "4B")["proceed"]


def test_recipes_of_runs_that_have_not_started(tmp_path, monkeypatch):
    from patientrsi import evaluate

    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setitem(evaluate.CONFIG, "run", "cross-4b")
    assert evaluate.planned_spec("dpo-20261207")["micro"] == evaluate.EXP["micro"]["dpo"]
    assert evaluate.planned_spec("added-20261208") == dict(
        method="added", seed=20261208, steps=evaluate.STEPS, config=CONFIG["_hash"], micro=2, checkpointing=False
    )


def test_balanced_halves_only_groups_that_behavior_does_not_separate():
    from trl.trainer.utils import nanstd

    from patientrsi.online import SPREAD, TIED

    item = dict(family="R5", base_family="R5", pole=None)
    s = [0.1 + 0.05 * i for i in range(2 * K)]
    full = next(m for m in (0, 1) if target(item, "a", m) == 1)
    m_a = [full] * (K - 2) + [1 - full] * 2  # line a: two replies miss the target
    m_b = [1 - full] * K  # line b: all meet it, only s differs
    for faithful in ([True] * 2 * K, [False] + [True] * (2 * K - 1)):
        plain = torch.tensor(reward("ranked", item, m_a + m_b, faithful, s)).view(2, K)
        trl = (plain - plain.mean(1, keepdim=True)) / (nanstd(plain, dim=1).unsqueeze(1) + 1e-4)
        got = torch.tensor(reward("balanced", item, m_a + m_b, faithful, s)).view(2, K)
        assert torch.allclose(got[0], trl[0], atol=1e-5)
        assert torch.allclose(got[1], TIED * trl[1], atol=1e-5)
        assert got.mean(1).abs().max() < 1e-6  # the trainer subtracts the group mean again without effect
        own = torch.tensor(reward("matched", item, m_a + m_b, faithful, s)).view(2, K)
        assert torch.allclose(own[0], trl[0], atol=1e-5)
        assert torch.allclose(own[1], (torch.tensor(s[K:]) - sum(s[K:]) / K) / SPREAD, atol=1e-5)
    for method in ("balanced", "matched"):
        assert reward(method, item, [1 - full] * K + [full] * K, [True] * 2 * K, s) == [0.0] * 2 * K


def test_selection_takes_the_better_candidate_that_meets_the_rule(monkeypatch):
    from analysis import cross

    def policy(da, joint, f=0.05):
        by = {f"p{i}": 0.01 * (i % 3) for i in range(12)}
        shift = {k: {p: v + x for p, x in by.items()} for k, v in dict(per_patient=da, joint_by=joint).items()}
        recognized = {k: {p: joint + x for p, x in by.items()} for k in ("manner_by", "case_by")}
        return shift | recognized | dict(F=f, copy=0.3 - joint)

    monkeypatch.setattr(cross, "aggregate", lambda rows: {k: dict(mean=rows[0][k]) for k in ("F", "copy")})
    seed = cross.SEEDS[0]

    def choose(**policies):
        return cross.select({("4B", m): {f"{m}-{seed}": x} for m, x in policies.items()})

    base = policy(0.90, 0.10)
    out = choose(vanilla=base, gated=policy(0.90, 0.25), staged=policy(0.91, 0.20))
    assert out["selected"] == "gated"
    out = choose(vanilla=base, gated=policy(0.85, 0.25), staged=policy(0.91, 0.20))
    assert out["selected"] == "staged" and not out["results"]["gated"]["all_seeds"]["checks"]["DA"]
    assert choose(vanilla=base, gated=policy(0.85, 0.25))["selected"] is None
    # Every baseline seed counts: matching the weakest of three is not enough, nor is beating the mean alone.
    for das, ours, fails in (((0.85, 0.95, 0.96), 0.86, "all_seeds"), ((0.95, 0.85, 0.85), 0.90, "own_seeds")):
        seeds = {f"vanilla-{x}": policy(da, 0.10) for x, da in zip(cross.SEEDS, das, strict=True)}
        out = cross.select({("4B", "vanilla"): seeds, ("4B", "staged"): {f"staged-{seed}": policy(ours, 0.25)}})
        result = out["results"]["staged"]
        assert out["selected"] is None and [k for k in ("all_seeds", "own_seeds") if not result[k]["proceed"]] == [
            fails
        ]
        assert result[fails]["pair"]["DA"]["delta"] == pytest.approx(ours - (0.92 if fails == "all_seeds" else 0.95))


def test_staged_continues_the_vanilla_run_of_its_size_and_seed(monkeypatch, tmp_path):
    from patientrsi import evaluate, online, train

    monkeypatch.setattr(online, "CONFIG", CONFIG | dict(run="cross-4b"))
    assert online.origin("staged", 7) == dict(origin=dict(run="acl21", name="vanilla-7", step=75))
    monkeypatch.setattr(online, "CONFIG", CONFIG | dict(run="cross-8b"))
    assert online.origin("staged", 7)["origin"]["run"] == "cross-8b"
    assert online.origin("gated", 7) == {}
    monkeypatch.setattr(evaluate, "ROOT", tmp_path / "runs/cross-8b")
    monkeypatch.setattr(evaluate, "CONFIG", CONFIG | dict(run="cross-8b"))
    assert evaluate.planned_spec("staged-20261208")["origin"]["name"] == "vanilla-20261208"

    monkeypatch.setattr(train, "ROOT", tmp_path / "runs/cross-4b")
    monkeypatch.setattr(train, "CKPT", tmp_path / "saves/cross-4b")
    start = dict(run="acl21", name="vanilla-7", step=75)
    old = tmp_path / "saves/acl21/vanilla-7/checkpoint-75"
    old.mkdir(parents=True)
    (old / "trainer_state.json").write_text("{}")
    (tmp_path / "runs/acl21/vanilla-7").mkdir(parents=True)
    (tmp_path / "runs/acl21/vanilla-7/schedule.json").write_text('{"result": ["p", "q"]}')
    save = tmp_path / "saves/cross-4b/staged-7"
    with pytest.raises(ValueError):
        train.continue_from(start, save, ["q", "p"])
    train.continue_from(start, save, ["p", "q"])
    train.continue_from(start, save, ["p", "q"])
    assert [p.name for p in save.iterdir()] == ["checkpoint-75"]


def test_identity_counts_only_when_both_lines_are_learned():
    from ocd_bench.spec import FAMILIES
    from patientrsi.online import SPREAD

    rng = random.Random(1)
    s = [rng.random() for _ in range(2 * K)]
    for f in FAMILIES:
        item = dict(family=f, base_family=f, pole=None)
        best = {side: next(m for m in range(-1, 3) if target(item, side, m) == 1) for side in "ab"}
        ok = [True] * 2 * K
        learned = [best["a"]] * K + [best["b"]] * K
        for method in ("gated", "gated_own"):
            # No single way of behaving is right for both lines, so it never earns an identity advantage.
            for m in range(-1, 3):
                if 0 <= target(item, "a", m) <= 1:
                    assert reward(method, item, [m] * 2 * K, ok, s) == [0.0] * 2 * K
            # One reply off target on one line closes the gate on the other line.
            other = next(m for m in range(-1, 3) if target(item, "b", m) == 0)
            out = reward(method, item, [*learned[:-1], other], ok, s)
            assert out[:K] == [0.0] * K and out[-1] < 0 < out[K]
            assert reward(method, item, learned, [False] + [True] * (2 * K - 1), s)[K:] == [0.0] * K
        full = torch.tensor(reward("gated", item, learned, ok, s)).view(2, K)
        own = torch.tensor(reward("gated_own", item, learned, ok, s)).view(2, K)
        z = torch.tensor(s).view(2, K)
        assert torch.allclose(full, (z - z.mean(1, keepdim=True)) / (z.std(1, keepdim=True) + 1e-4), atol=1e-4)
        assert torch.allclose(own, (z - z.mean(1, keepdim=True)) / SPREAD, atol=1e-5)
    null = dict(family="R0", base_family="R5", pole="good")
    m = next(m for m in (0, 1) if target(null, "a", m) == 1)
    assert reward("gated", null, [m] * 2 * K, [True] * 2 * K, s) == [0.0] * 2 * K


def test_gated_is_vanilla_wherever_behavior_differs():
    from trl.trainer.utils import nanstd

    rng = random.Random(2)
    item = dict(family="R5", base_family="R5", pole=None)
    for _ in range(300):
        m = [rng.randint(0, 1) for _ in range(2 * K)]
        ok = [rng.random() > 0.1 for _ in range(2 * K)]
        s = [rng.random() for _ in range(2 * K)]
        plain = torch.tensor(reward("vanilla", item, m, ok, s)).view(2, K)
        trl = (plain - plain.mean(1, keepdim=True)) / (nanstd(plain, dim=1).unsqueeze(1) + 1e-4)
        for method in ("gated", "gated_own", "staged", "soft"):
            got = torch.tensor(reward(method, item, m, ok, s)).view(2, K)
            for i in range(2):
                if plain[i].min() != plain[i].max():
                    assert torch.allclose(got[i], trl[i], atol=1e-5)


def test_soft_gate_follows_how_far_the_lines_are_told_apart():
    item = dict(family="R5", base_family="R5", pole=None)
    on = {side: next(m for m in (0, 1) if target(item, side, m) == 1) for side in "ab"}
    ok, s = [True] * 2 * K, [i / (2 * K) for i in range(2 * K)]
    full = torch.tensor(reward("gated", item, [on["a"]] * K + [on["b"]] * K, ok, s))
    assert torch.allclose(torch.tensor(reward("soft", item, [on["a"]] * K + [on["b"]] * K, ok, s)), full)
    for hits in range(K):
        m = [on["a"]] * K + [on["b"]] * hits + [on["a"]] * (K - hits)
        got = torch.tensor(reward("soft", item, m, ok, s))
        assert torch.allclose(got[:K], hits / K * full[:K], atol=1e-6)  # nothing for a policy that never adapts
    null = dict(family="R0", base_family="R5", pole="good")
    assert reward("soft", null, [on["a"]] * 2 * K, ok, s) == [0.0] * 2 * K


def test_probe_is_vanilla():
    from patientrsi.online import OWN_ADVANTAGE

    rng = random.Random(3)
    item = dict(family="R1", base_family="R1", pole=None)
    for _ in range(100):
        m, ok = [rng.randint(0, 3) for _ in range(2 * K)], [rng.random() > 0.1 for _ in range(2 * K)]
        s = [rng.random() for _ in range(2 * K)]
        assert reward("probe", item, m, ok, s) == reward("vanilla", item, m, ok, s)
    assert "probe" not in OWN_ADVANTAGE


def test_ablations_of_staged_change_one_thing():
    from patientrsi.online import CONTINUED, STAGED, origin
    from patientrsi.train import METHODS

    rng = random.Random(5)
    item = dict(family="R5", base_family="R5", pole=None)
    null = dict(family="R0", base_family="R5", pole="a")
    on = {side: next(m for m in (0, 1) if target(item, side, m) == 1) for side in "ab"}
    ok, s = [True] * 2 * K, [rng.random() for _ in range(2 * K)]
    learned, one = [on["a"]] * K + [on["b"]] * K, [on["a"]] * 2 * K  # both lines on target, or only line a
    for method in STAGED:
        assert reward(method, item, learned, ok, s) == reward("gated", item, learned, ok, s)
        got = reward(method, item, one, ok, s)
        assert got[K:] == [0.0] * K and any(got[:K]) == (method == "staged_open")
        assert not any(reward(method, null, [on["a"]] * 2 * K, ok, s))
    m = [rng.randint(0, 1) for _ in range(2 * K)]
    assert reward("vanilla_branch", item, m, ok, s) == reward("vanilla", item, m, ok, s)
    assert SPEAKER["staged"][0] == "both" and SPEAKER["staged_style"][0] == "style" and SPEAKER["staged_raw"][2] is None
    assert set(CONTINUED) <= set(METHODS) and all(origin(x, 7) == origin("staged", 7) for x in CONTINUED)


def test_identity_never_outweighs_behavior_in_a_batch():
    from patientrsi.online import SHARE, capped

    rng = random.Random(4)
    unit = lambda: [rng.gauss(0, 1) for _ in range(K)]  # noqa: E731
    mixed, tied = [0.0, 1.0] * (K // 2), [1.0] * K
    mass = lambda x: sum(v * v for v in x)  # noqa: E731
    for n, m in ((3, 5), (10, 2), (1, 12), (5, 0)):
        advantage = [v for _ in range(m + n) for v in unit()]
        out = capped(advantage, mixed * m + tied * n)
        assert out[: m * K] == advantage[: m * K]  # behavior groups are untouched
        identity, total = mass(out[m * K :]), mass(out)
        assert identity <= SHARE * total + 1e-9
        before = mass(advantage[m * K :]) / mass(advantage)
        assert identity == pytest.approx(SHARE * total if before > SHARE else mass(advantage[m * K :]))
        ratio = {round(a / b, 9) for a, b in zip(out[m * K :], advantage[m * K :], strict=True)}
        assert len(ratio) == 1 and 0 <= ratio.pop() <= 1  # one common factor keeps the order of the replies
    assert capped([0.0] * 2 * K, tied * 2) == [0.0] * 2 * K
