from analysis.history_voice import accuracy, turns


def test_shared_turns_are_read_once_and_patients_weigh_the_same():
    say = lambda who, text: dict(speaker=who, text=text)  # noqa: E731
    first = [say("therapist", "Hi."), say("patient", "Fine.")]
    items = [
        dict(patient_id="p", family="R1", prefix=first),
        dict(patient_id="p", family="R4", prefix=[*first, say("therapist", "Why?"), say("patient", "No idea.")]),
        dict(patient_id="p", family="R0", prefix=[say("therapist", "x"), say("patient", "control")]),
    ]
    rows = turns(dict(p=dict(style="direct")), items)
    assert [(r["text"], r["last"]) for r in rows] == [("Fine.", 1), ("No idea.", 1)]
    read = [dict(patient="a", style="direct", heard="direct")] * 3 + [dict(patient="b", style="direct", heard=None)]
    assert accuracy(read)[0] == 50
