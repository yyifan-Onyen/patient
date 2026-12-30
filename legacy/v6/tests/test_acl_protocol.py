import numpy as np
import pytest

from analysis.acl_human import alpha
from analysis.acl_stats import paired
from analysis.acl_tables import pattern_counts
from analysis.reproduce_acl import branch_values, speaking, style_scores
from ocd_bench import metrics
from patientrsi import evaluate
from patientrsi.online import credit, prompt_order, target
from patientrsi.protocol import BATCH, EXP, PAIRS, STEPS, K
from patientrsi.readout import audit_indices
from patientrsi.train import METHODS, budget


@pytest.mark.parametrize("method", METHODS)
def test_budget(method):
    for batch in (2, 4, 8):
        rows, accum = budget(method, batch)
        assert rows == batch * accum
        assert rows * (2 if method == "dpo" else 1) == BATCH == 256
        assert rows * STEPS * (2 if method == "dpo" else 1) == 32000
    with pytest.raises(ValueError):
        budget(method, 7)


def test_unpaired_and_paired_use_same_inputs():
    items = [dict(item_id=f"x{i}") for i in range(16)]
    flat, w = prompt_order(items, "vanilla")
    paired, v = prompt_order(items, "paired")
    assert w == 8 and len(flat) == 32 and v == 16 and len(paired) == PAIRS
    assert [f"{x}/{side}" for x in paired for side in "ab"] == flat
    assert prompt_order(items, "separate") == (flat, w)
    assert prompt_order(items, "direct") == (paired, v)


def test_branch_patterns_do_not_double_count_ties():
    counts = dict(correct=2, reversal=1, tie=3, never=1, always=1)
    run = {"errors": {"R5": counts}, "per_patient": dict.fromkeys(range(6))}
    assert pattern_counts(run, "R5") == (2, 1, 1, 1, 1)
    counts.update(always=3)
    with pytest.raises(ValueError, match="partition"):
        pattern_counts(run, "R5")


@pytest.mark.parametrize("family", ["R5", "R7", "R8"])
def test_anonymous_binary_patterns(family):
    cases = []
    for a, b in [(7, 2), (1, 0), (2, 4), (0, 0), (8, 8), (6, 6)]:
        cases.append({family: {f"{s}{j}": int(j < n) for s, n in (("a", a), ("b", b)) for j in range(8)}})
    expected, reverse = (2, 1) if family == "R5" else (1, 2)
    target = [24 / 48, 20 / 48, 4 / 48, expected / 6, reverse / 6, 1 / 6, 1 / 6, 1 / 6]
    np.testing.assert_allclose(branch_values(cases, family), target)
    cases[0][family]["a0"] = 2
    with pytest.raises(ValueError, match="binary readings"):
        branch_values(cases, family)


def test_vanilla_score_uses_own_pole():
    item = dict(base_family="R8", family="R8")
    assert target(item, "a", 1) == 0
    assert target(item, "b", 1) == 1
    assert target(dict(item, family="R0", pole="bad"), "a", 1) == 1
    assert target(dict(item, base_family="R6"), "a", -1) == 0.0
    assert target(dict(item, base_family="R6"), "b", -1) == 1.0
    assert target(dict(item, base_family="R1"), "a", 3) == 1.0


def test_variants_are_single_changes():
    a = [0, 1]
    b = [0, 0]
    u, v = metrics.win_rates(a, b, 1)
    item = dict(base_family="R5", family="R5", pole=None)
    r = dict(m_a=a, m_b=b, u_a=u, u_b=v, faithful=[True, False, True, True], replies_a=[0, 1], replies_b=[2, 3])
    replies = [dict(text="x", finish="stop", side=s) for s in "aabb"]
    assert credit("no_veto", item, r, replies) == [0.5, 1.0, 0.75, 0.75]
    assert credit("paired", item, r, replies) == credit("separate", item, r, replies) == [0.5, 0.0, 0.75, 0.75]
    assert credit("anchor", item, r, replies) == [0.0, 0.0, 0.75, 0.75]
    assert credit("direct", item, r, replies) == [0, 0, 1, 1]
    assert credit("absolute", item, r, replies, [1, 5, 3, 4]) == [0.2, 0, 0.6, 0.8]
    control = dict(item, item_id="control", family="R0", pole="good")
    assert credit("silent", control, r, replies) == [0] * 4
    assert credit("paired", control, r, replies) == [1.0, 0, 1.0, 1.0]
    assert credit("vanilla", control, r, replies) == [0, 0, 0, 0]
    assert credit("anchor", control, r, replies) == credit("vanilla", control, r, replies)
    assert prompt_order([control], "anchor") == prompt_order([control], "paired")
    replies[1]["finish"] = "length"
    assert credit("no_veto", item, r, replies)[1] == 0


def test_paired_resamples_entire_patients():
    a = [{"p": 0.6, "q": 0.2}, {"p": 0.4, "q": 0.6}]
    b = [{"p": 0.1, "q": 0.2}, {"p": 0.7, "q": 0.4}]
    result = paired(a, b)
    assert result["delta"] == pytest.approx(0.1)
    assert np.allclose(result["ci"], [0.1, 0.1])
    with pytest.raises(ValueError):
        paired(a, [{"z": 0}, {"z": 1}])


def test_no_unfrozen_test(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    assert evaluate.check_policy("dev", "base") == "base"
    with pytest.raises(FileNotFoundError):
        evaluate.check_policy("test", "base")


def test_matched_prompt_intervention_is_development_only(monkeypatch):
    def variant(cards, items, prompt, *args):
        return prompt

    monkeypatch.setattr(evaluate.sampling, "patient_rows", variant)
    for m in ("vanilla", "anchor"):
        model = f"{m}-20261207"
        assert evaluate.prompts({}, [], model, "core") == "standard"
        assert evaluate.prompts({}, [], "rules+" + model, "core") == "rules"
        with pytest.raises(ValueError, match="development-only"):
            evaluate.check_policy("test", "rules+" + model)
        with pytest.raises(ValueError, match="final matched"):
            evaluate.location("rules+" + model + "@75")


def test_one_audit_draw_per_branch():
    rows = [dict(side=s, item_id=i, k=k) for i in ("1", "2") for s in "ab" for k in range(K)]
    assert len(audit_indices(rows)) == 4
    assert {i // K for i in audit_indices(rows)} == set(range(4))


def test_ordinal_agreement_and_invalid_ratings():
    assert alpha([[1, 1], [4, 4], [2, 2]]) == 1.0
    assert alpha([[1, 1], [1, 1]]) is None
    assert alpha([[1, 5], [5, 1]]) < 0
    with pytest.raises(ValueError):
        alpha([[0, 1]])


def test_common_setup():
    assert EXP["steps"] == 125 and EXP["nulls"] == 400
    assert EXP["rank"] == 16 and EXP["alpha"] == 32


def test_binary_group_signal_uses_both_arms():
    from analysis.acl_diagnostics import binary_signal, raw_signal

    r = dict(family="R5", m_a=[1] * 8, m_b=[0] * 8)
    assert binary_signal(r, 8) == 0
    r["m_b"][0] = 1
    assert binary_signal(r, 1) == 0
    assert binary_signal(r, 4) == pytest.approx(0.5)
    assert binary_signal(r, 8) == 1
    a, b = metrics.win_rates(r["m_a"], r["m_b"], 1)
    result = raw_signal([dict(r, assigned=a + b, u_a=a, u_b=b, ps=metrics.ps(r["m_a"], r["m_b"], 1))])
    assert result["active"] == result["active_after"] == 1


def test_style_probe_chance_and_perfect_recovery():
    from analysis.acl_style import predict

    assert predict(np.zeros((3, 2, 4, 3)))["accuracy"] == 0.25
    assert predict(np.tile(np.eye(4), (4, 3, 1, 1)))["accuracy"] == 1.0


def test_public_style_probe_holds_out_patient_and_splits_ties():
    from analysis.acl_style import predict

    blocks = np.tile(np.eye(4), (4, 3, 1, 1))
    np.testing.assert_array_equal(style_scores(blocks), np.ones((4, 4)))
    np.testing.assert_array_equal(style_scores(blocks * 0), np.full((4, 4), 0.25))
    blocks[0] = blocks[0, :, ::-1]
    np.testing.assert_allclose(style_scores(blocks).mean(axis=1), predict(blocks)["per_case"])
    assert not style_scores(blocks)[0].any()
    with pytest.raises(ValueError):
        style_scores(blocks[:1])


def test_public_style_file_rejects_missing_or_repeated_dimensions(tmp_path):
    source = tmp_path / "example.csv"
    header = "method,seed,case,line,style," + ",".join(f"v{i}" for i in range(17)) + "\n"
    row = "example,0,1,1,1," + ",".join(["0"] * 17) + "\n"
    source.write_text(header + row)
    with pytest.raises(ValueError, match="Incomplete"):
        speaking(source)
    source.write_text(header + 2 * row)
    with pytest.raises(ValueError, match="duplicate"):
        speaking(source)


def test_training_diagnostics_use_trl_group_boundaries():
    from analysis.acl_diagnostics import varying_groups

    item = dict(m_a=[1, 1], m_b=[0, 0], assigned=[0.0, 0.0, 1.0, 1.0])
    assert varying_groups([item], "paired") == 1
    assert varying_groups([item], "vanilla") == 0
    assert varying_groups([dict(item, assigned=[0.0, 0.0, 1.0, 0.5])], "separate") == 0.5
    assert varying_groups([], "replace") is None


@pytest.mark.parametrize("family", ["R5", "R8"])
def test_anchored_binary_ties_and_opposite_set(family):
    from itertools import product

    from analysis.acl_diagnostics import binary_decomposition
    from ocd_bench.spec import direction
    from patientrsi.online import anchored_scores

    item = {"family": family, "base_family": family}
    for vector in product([0, 1], repeat=6):
        a, b = list(vector[:3]), list(vector[3:])
        u, v = metrics.win_rates(a, b, direction(family))
        r = dict(m_a=a, m_b=b, u_a=u, u_b=v)
        actual = anchored_scores(item, r)
        left = [target(item, "a", x) for x in a]
        right = [target(item, "b", x) for x in b]
        expected = [x * (1 + np.mean(right)) / 2 for x in left] + [x * (1 + np.mean(left)) / 2 for x in right]
        assert actual == pytest.approx(expected)
        assert binary_decomposition(dict(r, family=family)) == (len(set(vector)) == 1)


def test_constant_noncorrection_only_earns_credit_on_accurate_side():
    item = {"family": "R8", "base_family": "R8"}
    r = dict(
        m_a=[0] * 8,
        m_b=[0] * 8,
        u_a=[0.5] * 8,
        u_b=[0.5] * 8,
        replies_a=list(range(8)),
        replies_b=list(range(8, 16)),
        faithful=[True] * 16,
    )
    assert credit("anchor", item, r, []) == [0.5] * 8 + [0.0] * 8


def test_test_hash_commitment(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    (tmp_path / "freeze.json").write_text(json.dumps({"result": {"models": {"base": "base", "rules": "invalid"}}}))
    assert evaluate.check_policy("test", "base") == "base"
    with pytest.raises(ValueError):
        evaluate.check_policy("test", "rules")


def test_inflight_seed_must_match_frozen_recipe(monkeypatch, tmp_path):
    from ocd_bench.store import StaleResultError, write_json

    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "CKPT", tmp_path / "adapters")
    monkeypatch.setattr(evaluate, "SEEDS", [1])
    name = "paired-1"
    spec = dict(method="paired", seed=1, steps=STEPS, micro=4)
    write_json(tmp_path / "selection.json", {"method": "paired", "dev_evidence": ["aggregate"]})
    write_json(tmp_path / name / "spec.json", {"result": spec})
    lock = evaluate.freeze("paired", baselines=())
    assert lock["models"][name] is None
    with pytest.raises(FileNotFoundError):
        evaluate.check_policy("test", name)
    write_json(tmp_path / name / "done.json", spec | {"replies": STEPS * BATCH})
    folder = tmp_path / "adapters" / name / f"checkpoint-{STEPS}"
    write_json(folder / "trainer_state.json", {"global_step": STEPS})
    (folder / "adapter_model.safetensors").write_bytes(b"first weight")
    assert evaluate.check_policy("test", name) == evaluate.identity(name)
    assert evaluate.freeze("paired", baselines=()) == lock
    (folder / "adapter_model.safetensors").write_bytes(b"different weight")
    with pytest.raises(StaleResultError):
        evaluate.check_policy("test", name)
    write_json(tmp_path / name / "spec.json", {"result": spec | {"micro": 8}})
    with pytest.raises(ValueError):
        evaluate.check_policy("test", name)


def test_balanced_fidelity_reread():
    from collections import Counter

    from analysis.acl_fidelity import select

    cards = [str(i) for i in range(240)]
    picked = select(cards)
    assert len(picked) == 720
    assert set(Counter(p for p, _, _ in picked).values()) == {3}
    assert set(Counter((f, s) for _, f, s in picked).values()) == {60}
    assert picked == select(list(reversed(cards)))


def test_blind_csv_two_judges(tmp_path):
    from analysis.acl_human import score
    from ocd_bench.store import write_json

    key = {"f0": {"method": "a"}, "a1": {"method": "b"}}
    write_json(tmp_path / "private" / "key.json", {"result": key})
    files = [tmp_path / f"{i}.csv" for i in (1, 2)]
    for file in files:
        file.write_text(f"id,rater,plausibility,realism,consistency\nf0,{file.stem},1,3,4\na1,{file.stem},2,4,5\n")
    assert score(tmp_path, files)["agreement"] == dict(plausibility=1, realism=1, consistency=1)
    with pytest.raises(ValueError):
        score(tmp_path, files[:1])
    with pytest.raises(ValueError):
        score(tmp_path, files[:1] * 2)


def test_independent_ordinal_estimator_matches_pairwise():
    from analysis.acl_verify import superiority

    rng = np.random.default_rng(3983)
    for sign in (-1, 1):
        for _ in range(20):
            x = rng.integers(-1, 3, 8).tolist()
            y = rng.integers(-1, 3, 8).tolist()
            assert superiority(x, y, sign) == metrics.ps(x, y, sign)


def test_reuse_only_counts_exact_matches_across_three_cases():
    from analysis.acl_reuse import diagnostic
    from ocd_bench.spec import FAMILIES, direction

    rows = []
    for patient in range(3):
        for family in FAMILIES:
            a, b = (1, 0) if direction(family) == 1 else (0, 1)
            rows.append(
                dict(
                    family=family,
                    patient_id=patient,
                    ps=1,
                    m_a=[a] * K,
                    m_b=[b] * K,
                    draws=["Yes."] * K + [f"case number {patient}"] * K,
                )
            )
    d = diagnostic(rows)
    assert d["DA"] == 1
    assert d["copy"] == d["short"] == d["tied"] == 0.5
    assert d["medium"] == 0
    assert d["eligible"] == 0 and d["prefix"] is None
    longer = [dict(r, draws=["One two Three four five " + str(r["patient_id"])] * K + ["Yes."] * K) for r in rows]
    assert diagnostic(longer)["prefix"] == 1
    assert diagnostic(longer)["eligible"] == 0.5
    assert diagnostic(longer[:12])["prefix"] == 0
    d = diagnostic(rows[:12])
    assert d["copy"] == 0
    assert d["DA"] == d["tied"]


def test_attenuation_does_not_write_to_checkpoint(monkeypatch, tmp_path):
    from ocd_bench.store import read_json, write_json

    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "CKPT", tmp_path / "checkpoints")
    name = f"anchor-{evaluate.SEEDS[0]}"
    alias = evaluate.DEV_ATTENUATION + name
    write_json(tmp_path / name / "done.json", {"steps": STEPS})
    folder = evaluate.CKPT / name / f"checkpoint-{STEPS}"
    write_json(folder / "trainer_state.json", {"global_step": STEPS})
    write_json(folder / "adapter_config.json", {"r": 16, "lora_alpha": 32, "alpha_pattern": {}})
    (folder / "adapter_model.safetensors").write_bytes(b"test weight")
    assert evaluate.identity(name) != evaluate.identity(alias)
    assert read_json(folder / "adapter_config.json")["lora_alpha"] == 32
    other = evaluate.location(alias)
    assert other != folder and read_json(other / "adapter_config.json")["lora_alpha"] == 28
    assert (other / "adapter_model.safetensors").read_bytes() == b"test weight"
    with pytest.raises(ValueError, match="development-only"):
        evaluate.check_policy("test", alias)
    (other / "adapter_model.safetensors").write_bytes(b"edited weight")
    with pytest.raises(ValueError, match="unchanged"):
        evaluate.check_policy("dev", alias)


def test_numerical_evidence_uses_patient_denominators():
    from analysis import reproduce_acl as public

    rows = {}
    for family in (*public.FAMILIES, "R0"):
        sign = -1 if family in ("R7", "R8") else 1
        r = dict(sign=sign, flags=1, distinct=8, copied=2)
        for i in range(8):
            r["a" + str(i)] = int(sign == 1)
            r["b" + str(i)] = int(sign == -1 or family == "R0")
        rows[family] = r
    assert public.values(rows) == [1] * 7 + [False, 0.5, 4, 0.125]
    rows["R0"]["b0"] = rows["R0"]["b1"] = 0
    assert not public.values(rows)[7]
    rows["R0"]["b2"] = 0
    assert public.values(rows)[7]
    rows["R7"]["sign"] = 1
    with pytest.raises(ValueError, match="direction"):
        public.values(rows)


def test_numerical_evidence_resamples_patients_after_pairing_seeds():
    from analysis import reproduce_acl as public

    results = {
        ("a", 1): np.array([[0], [1]]),
        ("a", 2): np.array([[1], [0]]),
        ("b", 1): np.array([[0], [0]]),
        ("b", 2): np.array([[0], [0]]),
    }
    assert np.allclose(public.resample(results, "a", "b"), 0.5)
    results.pop(("b", 2))
    with pytest.raises(ValueError, match="Unmatched"):
        public.resample(results, "a", "b")


def test_lexical_cue_probe_is_blind_to_order_and_unknown_words():
    from analysis.acl_cues import accuracy, order, weights

    w = weights([dict(line_a="red red", line_b="blue blue")])
    assert order("RED blue.", "Blue red", w) == 0.5
    assert order("red", "unknown", w) == 1
    assert accuracy("unknown", "another", w) == 0.5
    assert accuracy("red", "blue", w) == 1
    assert accuracy("red", "red", w) == 0.5
    assert accuracy("blue", "red", w) == 0
