from collections import Counter

from ocd_bench.assign import assignments

THEMES = {d: [f"{d}-{i}" for i in range(20)] for d in ("contamination", "harm", "unacceptable", "symmetry")}


def test_test_split_is_balanced():
    rows = assignments("test", 80, 1, THEMES, seed=7)
    cells = Counter((r["dimension"], r["style"]) for r in rows)
    assert len(cells) == 16 and set(cells.values()) == {5}
    assert Counter(r["hidden_kind"] for r in rows) == {"taboo_thought": 40, "covert_ritual": 40}
    assert Counter(r["homework_status"] for r in rows) == {"not_done": 40, "partly_done": 40}
    combos = Counter((n["base_family"], n["pole"]) for r in rows for n in r["nulls"])
    assert len(combos) == 12 and max(combos.values()) - min(combos.values()) <= 1
    assert len({r["theme"] for r in rows}) == 80


def test_train_nulls_have_distinct_families():
    rows = assignments("train", 200, 3, THEMES, seed=7)
    assert all(len({n["base_family"] for n in r["nulls"]}) == 3 for r in rows)
    assert rows[0]["patient_id"] == "train-001" and rows[-1]["patient_id"] == "train-200"
