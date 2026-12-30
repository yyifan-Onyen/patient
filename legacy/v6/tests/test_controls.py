from pathlib import Path

from analysis import controls


def test_each_row_compares_the_trained_with_the_untrained_replies(monkeypatch, tmp_path):
    def reading(run, name, file):
        if file == "cut-J14":
            return [dict(patient="p", policy=k, manner=k == "reference") for k in ("trained", "reference")]
        if run != controls.OLD and "reworded" in file:
            return None
        return [dict(patient="p", style="direct", heard="direct" if name == "base" else "reserved")]

    monkeypatch.setattr(controls, "reading", reading)
    for row in ("whole", "reworded", "second", "cut"):
        trained, untrained = controls.pairs(row, controls.OLD, 1)
        assert trained == {"p": 0} and untrained == {"p": 100}, row
    assert not controls.pairs("reworded", controls.EIGHT, 1)
    entry = dict(delta=-10.0, ci=[-12.0, -8.0], seeds=[-9.0, -10.0, -11.0])
    controls.draw(
        {f"4B {r}": entry for _, rows in controls.GROUPS for r in rows} | {"8B whole": entry}, tmp_path / "x.pdf"
    )
    assert Path(tmp_path / "x.pdf").stat().st_size > 1000
