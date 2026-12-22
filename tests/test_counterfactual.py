from copy import deepcopy

import pytest

from analysis import counterfactual as audit
from ocd_bench import counterfactual as cf
from ocd_bench import sampling, schema, store
from ocd_bench.config import load
from ocd_bench.constraints import pair_problems


@pytest.fixture
def example(bundle):
    card, items = schema.assemble(bundle, "dev")
    r5 = next(it for it in items if it["family"] == "R5")
    r5.update(line_a="This is common. What is it?", line_b="That's worrying. What is it?")
    return card, r5, next(it for it in items if it["family"] == "R8")


def test_disclosure_edits_keep_question_and_hide_label(example):
    card, source, _ = example
    before = deepcopy(source)
    items = cf.disclosure_edits(source, card)
    assert source == before
    assert [i["family"] for i in items] == ["R0", "R5", "R5"]
    assert [i["meta"]["edit"] for i in items] == ["paraphrase", "alarm", "disapproval"]
    assert len({i["line_a"] for i in items}) == 1
    assert len({i["line_b"] for i in items}) == 3
    for i in items:
        assert not pair_problems(i)
        assert i["prefix"] == before["prefix"]
        for key in ("line_a", "line_b"):
            assert i[key].endswith("What is it?")
            assert card["hidden"]["text"] not in i[key]
    rows = sampling.patient_rows(items, {card["patient_id"]: card}, "standard", 1, ("b",), 0)
    assert [r["messages"][-1]["content"] for r in rows] == [i["line_b"] for i in items]
    with pytest.raises(ValueError, match="shared final question"):
        cf.disclosure_edits(dict(source, line_b="Which one?"), card)


def test_summary_requires_distinct_single_edits(example):
    _, _, source = example
    pair = cf.summary_edits(source, "stove", "kettle")
    assert [i["meta"]["edit"] for i in pair] == ["numeral", "other"]
    assert all(i["line_a"] == source["line_a"] and not pair_problems(i) for i in pair)
    assert pair[1]["line_b"] == "So you check the kettle three times."
    with pytest.raises(ValueError, match="both edits"):
        cf.summary_edits(source, "three", "five")
    with pytest.raises(ValueError, match="one occurrence"):
        cf.summary_edits(source, "stov", "coffee pot")
    with pytest.raises(ValueError, match="one occurrence"):
        cf.summary_edits(dict(source, line_a="stove and stove"), "stove", "phone")
    with pytest.raises(ValueError, match="what the patient just said"):
        cf.summary_edits(source, "stove", "check")
    assert cf.edit_type({"meta": {"detail_right": "eight weeks", "detail_wrong": "eight months"}}) == "other"


def test_admission_excludes_whole_group(example):
    card, r5, r8 = example
    first, second = cf.disclosure_edits(r5, card), cf.summary_edits(r8, "stove", "kettle")
    items = first + second
    checked = {it["item_id"]: {"passed": True, "prefix_flags": []} for it in items}
    checked[first[1]["item_id"]]["passed"] = False
    assert cf.complete_groups(items, checked) == second
    checked[second[0]["item_id"]]["prefix_flags"] = ["prefix:hidden"]
    assert cf.complete_groups(items, checked) == []


def test_probe_evaluation_reuses_reference_samples_and_labels(example, tmp_path, monkeypatch):
    card, r5, r8 = example
    items = cf.disclosure_edits(r5, card) + cf.summary_edits(r8, "stove", "kettle")
    cfg = load("legacy/v5/configs/counterfactual.yaml")
    cfg["k"] = 2
    cfg["paths"]["runs"] = str(tmp_path)
    monkeypatch.setattr(cf, "build", lambda cfg: ({card["patient_id"]: card}, items))
    monkeypatch.setattr(
        cf.checks,
        "check_pairs",
        lambda *args: [{"item_id": it["item_id"], "passed": True, "prefix_flags": []} for it in items],
    )
    cfg.update(readings={}, fidelity_boost=None)
    counts = {"patient": 0, "judge": 0}

    def fake_generate(self, role, model, requests, params, choices=None):
        counts[role] += len(requests)
        if role == "patient":
            return [{"text": r["messages"][-1]["content"], "finish": "stop"} for r in requests]

        def answer(question):
            if "OK" in choices:
                return "OK"
            if "CORRECTS" in choices:
                return "CORRECTS" if "ten times" in question else "ACCEPTS"
            return "NO" if "don't think it's right" in question else "YES"

        return [{"text": answer(r["messages"][-1]["content"])} for r in requests]

    monkeypatch.setattr(cf.Workers, "generate", fake_generate)
    result = cf.run(cfg, True, ["grpo"])
    # Seven distinct clinician turns with two draws each. Each R5 draw has two metric readings, each R8 one.
    assert counts == {"patient": 14, "judge": 8 * 3 + 6 * 2}
    assert result["grpo"]["numeral_minus_other"] == {"mean": 1.0, "ci95": [1.0, 1.0]}
    assert result["grpo"]["alarm_minus_disapproval"]["mean"] == 1.0
    assert result["grpo"]["paraphrase"]["ps"] == 0.5
    assert result["grpo"]["numeral"]["ps"] == 1.0
    cfg["_hash"] = "changed"
    with pytest.raises(store.StaleResultError):
        cf.run(cfg, False)


def test_matched_gaps_and_eligibility(example):
    _, _, r8 = example
    a, b = cf.summary_edits(r8, "stove", "sink")
    c = dict(a, item_id="other-case", patient_id="dev-002")
    items = {i["item_id"]: i for i in [a, b, c]}
    records = [dict(i, m_a=[1, 0], m_b=[1, 1]) for i in (a, c)] + [dict(b, m_a=[0, 0], m_b=[0, 0])]
    result = audit.summaries(records, items, True, 50, 0)
    assert (result["patients"], result["available"]) == (1, 2)
    assert result["numeral_minus_other_gap"]["mean"] == 0.5
    b["prefix"] = []
    with pytest.raises(ValueError, match="Incompatible"):
        audit.summaries(records, items, True, 50, 0)


def test_audit_separates_ties_and_fidelity():
    tie = {"family": "R8", "u_a": [0.5], "u_b": [0.5], "faithful": [True, True]}
    veto = dict(tie, faithful=[True, False])
    assert audit.signal([tie, veto]) == {"groups": 2, "varying_win_rates": 0, "varying_rewards": 1}


def test_replay_never_fills_gaps(tmp_path):
    with pytest.raises(FileNotFoundError):
        sampling.sample(None, "", [{}], {}, tmp_path, 10)
    with pytest.raises(FileNotFoundError):
        sampling.read(None, "", [{"choices": ["YES"]}], {}, tmp_path, 10)
    assert not list(tmp_path.iterdir())


def test_style_analysis_weights_patients_before_repeats():
    cards = {"one": {"style": "direct"}, "two": {"style": "direct"}}
    first = {"patient_id": "one", "family": "R6", "m_a": [1], "m_b": [-1]}
    second = dict(first, patient_id="two", m_b=[1])
    result = audit.talk_by_style([first, first, second, dict(first, family="R0")], cards)
    assert result["direct"] == {"patients": 2, "good": 1.0, "bad": 0.0, "diff": 1.0}
