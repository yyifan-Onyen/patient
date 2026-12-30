from itertools import combinations, product
from statistics import mean

import pytest

from analysis import counterfactual, rephrasing, stance_probe
from ocd_bench import metrics
from ocd_bench.spec import BAD, GOOD, NULL, direction


def test_binary_credit_matches_exhaustive_subsampling():
    a, b = [0, 1, 1, 0], [0, 0, 1, 0]
    for family in ("R5", "R8"):
        sign = direction(family)
        ua, ub = metrics.win_rates(a, b, sign)
        row = dict(family=family, m_a=a, m_b=b, u_a=ua, u_b=ub, ps=metrics.ps(a, b, sign), faithful=[True] * 8)
        observed = counterfactual.binary_signal([row])["varying_before_veto_by_draws_per_side"]
        for n in (1, 2, 4):
            expected = []
            for x, y in product(combinations(a, n), combinations(b, n)):
                u, v = metrics.win_rates(x, y, sign)
                expected.append(len(set(u + v)) > 1)
            assert observed[n] == pytest.approx(mean(expected))


def test_rephrasing_requires_shared_anchors_and_scores_both_new_lines():
    original = dict(
        item_id="item",
        patient_id="p",
        family="R8",
        base_family="R8",
        pole=None,
        prefix=[],
        disclosed=[],
        line_a="accurate",
        line_b="error",
        m_a=[0],
        m_b=[1],
        ps=1.0,
    )
    left = dict(original, item_id="L", family=NULL, meta={"slot": True}, pole=GOOD, m_a=[0], m_b=[1], line_b="wording1")
    right = dict(left, item_id="R", pole=BAD, line_a="error", line_b="wording2", m_a=[0], m_b=[0])
    assert not rephrasing.match([original, left])
    with pytest.raises(ValueError, match="anchors"):
        rephrasing.match([original, left, dict(right, line_a="other")])
    with pytest.raises(ValueError, match="histories"):
        rephrasing.match([original, left, dict(right, disclosed=["other"])])
    rows = [original, left, right]
    assert rephrasing.scores(rephrasing.match(rows), rows, 1).tolist() == [[1.0, 0.5, 0.0]]


def test_stance_contrasts_use_patient_as_unit():
    pairs = {
        "p": {"numeral": [3, 2], "other": [1, 2], "reference": [0, 0]},
        "q": {"numeral": [0, 0], "other": [1, 3], "reference": [0, 0]},
    }
    result = stance_probe.summarize(pairs, "R8", 100, 7)["numeral_minus_other"]
    assert result["mean"] == -0.5
    assert result["template_means"] == [0.5, -1.5]
    assert result["positive"] == 1


def test_shared_prompt_likelihoods_match_full_teacher_forcing():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    contexts = [[3, 4, 5], [3, 4, 6, 7]]
    replies = [[8, 9, 2], [10, 2]]
    cfg = Qwen3Config(
        vocab_size=20,
        hidden_size=16,
        num_attention_heads=2,
        head_dim=8,
        num_key_value_heads=1,
        intermediate_size=32,
        num_hidden_layers=2,
    )
    with torch.inference_mode():
        model = Qwen3ForCausalLM(cfg).eval()
        ll = stance_probe.likelihoods(model, contexts, replies, 0)
        for i, context in enumerate(contexts):
            for j, reply in enumerate(replies):
                ids = torch.tensor([context + reply])
                labels = ids.clone()
                labels[:, : len(context)] = -100
                expected = -model(input_ids=ids, labels=labels).loss.item() * len(reply)
                assert ll[i][j] == pytest.approx(expected, abs=1e-5)


def test_select_requires_both_labels_on_one_line_and_judge_agreement():
    from analysis.disclosure_check import select

    item = {"patient_id": "p", "meta": {"source": "p5"}}
    r = dict(
        item_id="p5",
        patient_id="p",
        family="R5",
        m_a=[1, 0],
        m_b=[0, 1],
        faithful=[True] * 4,
        replies_a=[0, 1],
        replies_b=[2, 3],
    )
    replies = [dict(item_id="p5", side=s, k=k, text=f"{s}{k}", finish="stop") for s in ("a", "b") for k in range(2)]
    assert select(item, r, r, replies) == ("a", "a0", "a1")
    assert select(item, r, dict(r, m_a=[0, 0]), replies) == ("b", "b1", "b0")
    assert select(item, dict(r, faithful=[True, False, True, False]), r, replies) is None
    with pytest.raises(ValueError, match="Unaligned"):
        select(item, r, r, replies[::-1])


def test_free_generation_config_keeps_probe_and_restricts_devices():
    from ocd_bench.config import load

    old = load("legacy/v5/configs/counterfactual.yaml")
    cfg = load("legacy/v5/configs/counterfactual_567.yaml")
    assert all(cfg[key] == old[key] for key in ("counterfactual", "arms", "decoding", "split", "bench", "k", "seed"))
    assert cfg["run"] != old["run"]
    assert set(cfg["gpus"]) == {5, 6, 7}
    placements = [*cfg["workers"].values(), cfg["fidelity_boost"]["extra"]]
    assert {p["gpu"] for replicas in placements for p in replicas} == {5, 6, 7}


def test_rewording_sensitivity_keeps_matched_nonselection_cases(monkeypatch):
    from ocd_bench import bench, store
    from ocd_bench.spec import FAMILIES

    items = []
    for pid, original_ps in (("dev-020", 0), ("dev-021", 1)):
        for family in FAMILIES:
            target = 1 if family == "R4" else original_ps
            x = int((direction(family) == 1) == bool(target))
            src = {
                "patient_id": pid,
                "family": family,
                "item_id": pid + family,
                "base_family": family,
                "pole": None,
                "line_a": "a",
                "line_b": "b",
                "prefix": [],
                "disclosed": [],
                "ps": target,
                "m_a": [x],
                "m_b": [1 - x],
            }
            items.append(src)
            for pole, line, val in ((GOOD, "a", x), (BAD, "b", 1 - x)):
                items.append(
                    dict(
                        src,
                        family=NULL,
                        item_id=pid + family + line,
                        pole=pole,
                        meta={"slot": True},
                        line_a=line,
                        line_b=line + " changed",
                        m_a=[val],
                        m_b=[val],
                    )
                )
    monkeypatch.setattr(bench, "load", lambda cfg, split: ({}, items))
    monkeypatch.setattr(store, "read_jsonl", lambda path: items)
    monkeypatch.setattr(rephrasing.Path, "read_text", lambda path: "")
    paths = {"v5": "one", "v5_jtest": "two"}
    cfg = {
        "paths": {"runs": "."},
        "performance": {
            "reference": "base",
            "ours": "trained",
            "dev_v5_exclude": "ex",
            "seed": 1,
            "rounds": 20,
            "arms": {"base": paths, "trained": paths},
        },
        "k": 1,
    }
    all_cases = rephrasing.audit(cfg, omit_r4=True)
    assert all_cases["groups"] == 10
    assert all_cases["v5"]["base"]["DA"]["rephrased"] == pytest.approx(0.5)
    subset = rephrasing.audit(cfg, nonselection=True, omit_r4=True)
    assert (subset["patients"], subset["groups"]) == (1, 5)
    assert subset["v5_jtest"]["base"]["DA"]["rephrased"] == pytest.approx(1.0)
    assert subset["v5"]["paired_gain"]["rephrased"]["ci95"] == [0, 0]
