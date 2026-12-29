import numpy as np
import pytest

from analysis import acl_manner
from patientrsi.protocol import SEEDS


def test_accuracy_joins_the_report_even_before_other_readings(monkeypatch):
    stored = {
        ("8B", "vanilla"): {"vanilla-1": dict(mean=45.0)},
        ("4B", "dpo"): {f"dpo-{s}": dict(mean=60.0 + i) for i, s in enumerate(SEEDS)},
    }
    monkeypatch.setattr(acl_manner, "accuracy", lambda size, method: stored.get((size, method), {}))
    rows = {"4B": [("dpo", "DPO"), None, ("sft", "SFT")], "8B": [("vanilla", "Vanilla")]}
    report = acl_manner.add_accuracy({"4B/dpo": dict(seeds=["a", "b", "c"], stats={"DA": 1})}, rows)
    assert report["4B/dpo"]["stats"]["accuracy"] == dict(mean=pytest.approx(0.61), sd=pytest.approx(0.01))
    assert report["8B/vanilla"] == dict(seeds=["vanilla-1"], stats=dict(accuracy=dict(mean=0.45, sd=None)))
    assert "4B/sft" not in report
    # A mean over fewer seeds than the other cells would mislead.
    with pytest.raises(ValueError):
        acl_manner.add_accuracy({"4B/dpo": dict(seeds=["a"], stats={})}, rows)


def test_classifier_table_keeps_seeds_apart_and_states_the_widest_interval():
    def read(size, method, words="all", source=""):
        if source:
            return {f"dpo-{SEEDS[0]}": dict(mean=61.0, ci=[60.0, 62.0])} if (size, method) == ("4B", "dpo") else {}
        if (size, method) == ("4B", "base"):
            return {"base": dict(mean=70.0, ci=[67.0, 72.0])}
        if (size, method) == ("4B", "vanilla"):
            return {f"vanilla-{SEEDS[2]}": dict(mean=36.0 if words == "all" else 34.0, ci=[35.0, 37.0])}
        return {}

    told = {k: dict(mean=91.2, ci=[88.0, 94.2]) for k, _ in acl_manner.INPUTS}
    lines = acl_manner.classifier_table(told, read)
    assert r"\quad Untrained & $70.0$ &  &  & $70.0$ &  &  \\" in lines
    assert r"\quad Vanilla GRPO &  &  & $36.0$ &  &  & $34.0$ \\" in lines
    assert "at most 3.0 points" in lines[1] and not any("Qwen3-8B" in s for s in lines)
    start = next(i for i, s in enumerate(lines) if "trained on replies of the untrained patient" in s)
    assert lines[start + 1] == r"\quad DPO & $61.0$ &  &  & $61.0$ &  &  \\"
    assert sum("$91.2$" in s for s in lines) == len(acl_manner.INPUTS)


def test_recognition_can_leave_out_one_manner_and_waits_for_every_policy(monkeypatch):
    table, style = np.array([[3, 1, 0, 0], [0, 4, 0, 0], [0, 0, 0, 4]]), np.array([0, 1, 3])
    monkeypatch.setattr(acl_manner, "counts", lambda p, *_: None if p == "late" else (table, style))
    assert acl_manner.recognition(["x", "y"], "dev", "J14", "plain") == {0: 0.75, 1: 1.0, 2: 1.0}
    assert acl_manner.recognition(["x"], "dev", "J14", "plain", without=3) == {0: 0.75, 1: 1.0}
    assert acl_manner.recognition(["x", "late"], "dev", "J14", "plain") is None


def test_inputs_are_scored_on_held_out_patients_over_several_splits():
    style = {f"p{i}": acl_manner.classifier.ORDER[i % 4] for i in range(40)}
    said = dict(
        zip(acl_manner.classifier.ORDER, ("just facts", "not sure", "whatever you say", "sorry doctor"), strict=True)
    )
    clear = acl_manner.everywhere([dict(patient=p, text=said[s]) for p, s in style.items()], style)
    assert len(clear) == 40 and set(clear.values()) == {1.0}


def test_cut_replies_are_compared_in_pairs():
    answers = [
        dict(patient=p, policy=policy, manner=policy == "reference" or p == "a", case=True)
        for p in "ab"
        for policy in ("reference", "trained")
        for _ in range(3)
    ]
    cells = acl_manner.cut_rows(answers)
    assert cells[:2] == ["$100.0$", "$50.0$"] and cells[2].startswith("$-50.0$")
    assert cells[3:] == ["$100.0$", "$100.0$", "$+0.0$ $[0.0,0.0]$"]


def test_runs_at_8b_are_listed_once_their_test_replies_are_read():
    from analysis.acl_manner import eight

    assert eight(lambda name: name.endswith(("07", "09"))) == ["cross-8b/vanilla-20261207", "cross-8b/vanilla-20261209"]
