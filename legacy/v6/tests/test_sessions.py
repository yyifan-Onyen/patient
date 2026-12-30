import pytest

from analysis import sessions
from ocd_bench import downstream


def test_a_session_alternates_and_every_turn_sees_the_history(monkeypatch, tmp_path):
    card = dict(profile=dict(name="Ann"), homework=dict(task="wait"), style="direct")
    item = dict(patient_id="p", prefix=[dict(speaker="therapist", text="Hi."), dict(speaker="patient", text="Fine.")])
    monkeypatch.setattr(sessions.evaluate, "design", lambda split, part: ({"p": card}, [item | dict(disclosed=[])]))
    monkeypatch.setattr(sessions, "FOLDER", tmp_path)
    monkeypatch.setattr(sessions, "patient_messages", lambda card, history, line, variant: [len(history), line])
    seen = []

    def patient(name, rows):
        seen.append([r["messages"] for r in rows])
        return [dict(text=f"reply {len(seen)}", finish="stop") for _ in rows]

    talks = sessions.talk("acl21/base", patient, lambda rows: [dict(text=f"line {len(seen)}") for _ in rows])
    assert [t["version"] for t in talks] == list(downstream.VERSIONS)
    assert [x[0][0] for x in seen] == [2 + 2 * t for t in range(sessions.TURNS)]
    assert talks[0]["history"][-1] == dict(speaker="patient", text=f"reply {sessions.TURNS}")
    assert [x["line"] for x in talks[0]["turns"]] == [f"line {t}" for t in range(sessions.TURNS)]


def test_spread_between_manners_averages_the_versions():
    styles = dict(zip("abcd", sessions.STYLES, strict=True))
    rows = [
        dict(patient_id=p, version=v, facts=i if v == "original" else 1)
        for v in downstream.VERSIONS
        for i, p in enumerate(styles)
    ]
    assert sessions.between(rows, styles, "facts") == pytest.approx(1.2909944 / 4)


def test_seeds_are_averaged_per_session_and_the_table_shows_the_gap():
    ids = [f"p{i}" for i in range(8)]
    styles = dict(zip(ids, [*sessions.STYLES] * 2, strict=True))

    def run(name, right, talk):
        rows = [dict(patient=p, turn=t, style=styles[p], heard=right) for p in ids for t in range(sessions.TURNS)]
        made = [
            dict(patient_id=p, version=v, facts=2, hidden=1, talk=talk if v == "original" else 0.0)
            for p in ids
            for v in downstream.VERSIONS
        ]
        same = dict.fromkeys(ids, 0.5)
        return dict(name=name, manner=rows, outcomes=made, heard=same, words=same)

    merged = sessions.average([run("a", None, 1.0)["outcomes"], run("b", None, 0.0)["outcomes"]])
    assert merged[0]["talk"] == 0.5 and merged[1]["talk"] == 0
    found = {"Untrained": [run("base", None, 0.0)], "Vanilla GRPO": [run("a", None, 1.0), run("b", None, 0.0)]}
    rows = sessions.summarize(found, styles)
    assert rows["Vanilla GRPO"]["gaps"]["talk"]["gap"] == 0.5
    lines = sessions.table(rows)
    assert r"\quad difference &  & $0.0$\,[$0.0, 0.0$] \\" in lines
    assert r"Change talk & $0.00$\,[$0.00, 0.00$] & $0.50$\,[$0.50, 0.50$] \\" in lines


def test_the_coin_is_matched_on_recognition_and_mixes_the_gaps():
    ids = [f"p{i}" for i in range(8)]

    def run(heard, gap):
        made = [
            dict(patient_id=p, version=v, facts=2 * (v == "original"), hidden=1, talk=gap if v == "original" else 0.0)
            for p in ids
            for v in downstream.VERSIONS
        ]
        return dict(heard=dict.fromkeys(ids, heard), outcomes=made)

    found = {"Vanilla GRPO": [run(0.2, 1.0)], "Intervention 3": [run(0.6, 0.0)], "Sum of two updates": [run(0.3, 1.0)]}
    p, extra = sessions.mixture(found)
    assert p == pytest.approx(0.25)
    assert extra["talk"]["delta"] == pytest.approx(0.25)
    assert extra["facts"]["delta"] == pytest.approx(0) and extra["hidden"]["delta"] == pytest.approx(0)
