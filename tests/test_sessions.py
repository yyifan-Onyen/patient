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
