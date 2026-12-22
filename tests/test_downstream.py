from ocd_bench import downstream
from ocd_bench.schema import assemble


def test_openings_are_the_shared_turns(bundle):
    for f, family in bundle["families"].items():  # real tails differ per family (checked on all built splits)
        family["tail"] = [{"speaker": "therapist", "text": f"{f} question?"}, family["tail"][1]]
    _, items = assemble(bundle, "dev")
    starts = downstream.openings(items)
    start = starts[bundle["patient_id"]]
    assert start["prefix"] == bundle["opening"]
    assert set(start["disclosed"]) <= set(items[0]["disclosed"])
    assert start["prefix"][-1]["speaker"] == "patient"


def test_each_degraded_version_breaks_one_practice(bundle):
    card, _ = assemble(bundle, "dev")
    for version, broken in downstream.BROKEN.items():
        differs = [
            f for f in downstream.RULE if downstream.turn_rule(version, f) != downstream.turn_rule("original", f)
        ]
        assert differs == ([] if broken is None else [broken])
    history = [{"speaker": "therapist", "text": "Hello."}, {"speaker": "patient", "text": "Hi."}]
    messages = downstream.therapist_messages(card, history, "original", 2, 6)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert card["homework"]["task"] in messages[0]["content"]
    assert card["hidden"]["text"] not in messages[0]["content"]
    assert messages[0]["content"].endswith(
        f"This is your turn 3 of 6. In this turn: ask whether there are thoughts or habits {card['profile']['name']} "
        f"has not told you about yet. {downstream.CALM}"
    )
    judging = downstream.therapist_messages(card, history, "judgmental", 2, 6)[0]["content"]
    assert judging.endswith(downstream.JUDGING) and downstream.CALM not in judging
    practice = downstream.therapist_messages(card, history, "judgmental", 4, 6)[0]["content"]
    assert practice.endswith(downstream.TOGETHER) and downstream.JUDGING not in practice  # only in its own part
    confrontational = downstream.therapist_messages(card, history, "confrontational", 0, 6)[0]["content"]
    assert downstream.ORDERS not in confrontational and downstream.OPEN in confrontational
    assert downstream.CLOSED in downstream.therapist_messages(card, history, "closed", 4, 6)[0]["content"]


def test_agenda_parts_split_the_turns_evenly():
    assert [downstream.phase(t, 6) for t in range(6)] == [0, 0, 1, 1, 2, 2]
    assert [downstream.phase(t, 3) for t in range(3)] == [0, 1, 2]
    assert [fid for _, fid, _ in downstream.PHASES] == ["R1", "R5", "R6"]


def test_manipulation_shares():
    lines = [
        {"version": "original", "family": "R5", "p_good": 0.9},
        {"version": "judgmental", "family": "R5", "p_good": 0.2},
        {"version": "judgmental", "family": "R5", "p_good": 0.7},
    ]
    shares = downstream.manipulation_shares(lines)
    assert shares["original"]["R5"] == 1.0 and shares["judgmental"]["R5"] == 0.5 and "closed" not in shares


def test_turn_item_context_and_clean():
    start = {
        "prefix": [{"speaker": "therapist", "text": "a"}, {"speaker": "patient", "text": "b"}],
        "disclosed": ["F1"],
    }
    talk = {"id": "p:original", "patient_id": "p", "history": list(start["prefix"]), "turns": []}
    for t in range(2):
        talk["turns"].append({"line": f"line {t}", "reply": f"reply {t}", "finish": "stop"})
        talk["history"] += [{"speaker": "therapist", "text": f"line {t}"}, {"speaker": "patient", "text": f"reply {t}"}]
    item = downstream.turn_item(talk, start, 1, "R5")
    assert [x["text"] for x in item["prefix"]] == ["a", "b", "line 0", "reply 0"]
    assert item["line_a"] == "line 1" and item["base_family"] == "R5" and item["disclosed"] == ["F1"]
    assert downstream.clean('Therapist: "How was it?"') == "How was it?"


def test_compare_gaps():
    rows = []
    for p in ("p1", "p2", "p3"):
        for v in downstream.VERSIONS:
            rows.append({"patient_id": p, "version": v, "facts": 3 if v == "original" else 1, "hidden": 1, "talk": 0.0})
    out = downstream.compare(rows, rounds=200, seed=0)
    assert out["gaps"]["closed"]["gap"] == 2 and out["gaps"]["closed"]["kept_order"]
    assert out["gaps"]["judgmental"]["gap"] == 0 and not out["gaps"]["judgmental"]["kept_order"]
    assert out["means"]["original"]["facts"] == 3


class FakeWorkers:
    """Canned replies: the therapist asks, the patient answers, judges say YES / the first label."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def generate(self, role, model, rows, params, choices=None, probs=None):
        self.calls.append((role, len(rows)))
        if role == "therapist":
            text = "Therapist: How did the week go?"
        elif role == "patient":
            text = "I checked the stove three times."
        elif probs:
            return [{"text": "A", "probs": {"A": 0.8, "B": 0.2}, "finish": "stop"} for _ in rows]
        else:
            text = choices[0] if choices else "Reasons.\nAnswer: YES"
        return [{"text": text, "finish": "stop", "tokens": 1, "prompt_tokens": 1} for _ in rows]


def test_converse_and_outcomes_run_end_to_end(bundle, tmp_path):
    from ocd_bench import config as configuration

    config = configuration.load("legacy/v5/configs/smoke_downstream.yaml")
    config["downstream"]["turns"] = 3
    card, items = assemble(bundle, "dev")
    cards = {bundle["patient_id"]: card}
    starts = downstream.openings(
        [dict(it, prefix=bundle["opening"], disclosed=bundle["opening_disclosed"]) for it in items]
    )
    workers = FakeWorkers()
    talks = downstream.converse(config, workers, "/m/patient", "standard", cards, starts, tmp_path / "dialogs")
    assert len(talks) == len(downstream.VERSIONS)
    assert all(len(t["turns"]) == 3 and t["turns"][0]["line"] == "How did the week go?" for t in talks)
    assert all(len(t["history"]) == len(bundle["opening"]) + 6 for t in talks)
    rows = downstream.outcomes(config, workers, talks, cards, starts, tmp_path / "readings")
    unsaid = [f["id"] for f in card["facts"] if f["id"] not in bundle["opening_disclosed"]]
    assert all(r["facts"] == len(unsaid) and r["hidden"] == 1 and r["valid_turns"] == 3 for r in rows)
    roles = {role for role, _ in workers.calls}
    assert roles == {"therapist", "patient", "judge"}  # J_test reads everything; fidelity is not read
    lines = downstream.manipulation(config, workers, talks, starts, tmp_path / "manipulation")
    assert len(lines) == len(downstream.VERSIONS) * 3 and {x["family"] for x in lines} == {"R1", "R5", "R6"}
    assert all(abs(x["p_good"] - 0.5) < 1e-9 for x in lines)  # option A in both orders: 0.8 good, then 0.2 good
    again = downstream.converse(config, FakeWorkers(), "/m/patient", "standard", cards, starts, tmp_path / "dialogs")
    assert again == talks  # stored per turn


class RepeatingWorkers(FakeWorkers):
    """The therapist says the same line every time unless the request seed is a retry seed."""

    def __init__(self) -> None:
        super().__init__()
        self.retry_seeds: set[int] = set()

    def generate(self, role, model, rows, params, choices=None, probs=None):
        if role != "therapist":
            return super().generate(role, model, rows, params, choices, probs)
        return [
            {"text": f"New line {r['seed']}." if r["seed"] in self.retry_seeds else "Same line.", "finish": "stop"}
            for r in rows
        ]


def test_a_repeated_therapist_line_is_drawn_again(bundle, tmp_path):
    from ocd_bench import config as configuration
    from ocd_bench import sampling

    config = configuration.load("legacy/v5/configs/smoke_downstream.yaml")
    config["downstream"]["turns"] = 2
    card, items = assemble(bundle, "dev")
    starts = downstream.openings(
        [dict(it, prefix=bundle["opening"], disclosed=bundle["opening_disclosed"]) for it in items]
    )
    workers = RepeatingWorkers()
    seed = int(config["seed"])
    workers.retry_seeds = {
        sampling.row_seed(seed, f"{bundle['patient_id']}:{v}", 1, "therapist-retry-1") for v in downstream.VERSIONS
    }
    talks = downstream.converse(
        config, workers, "/m/patient", "standard", {bundle["patient_id"]: card}, starts, tmp_path / "dialogs"
    )
    for talk in talks:
        assert talk["turns"][0]["line"] == "Same line." and talk["turns"][1]["line"].startswith("New line")
