from analysis.margin import change, collect, excluded, table


def test_change_pools_and_keeps_seeds():
    base = {f"p{i}": 0.4 for i in range(20)}
    got = [{p: 0.5 for p in base}, {p: 0.3 for p in base}]
    pooled, one, two = change(got, base)
    assert abs(pooled[0]) < 1e-9 and abs(one[0] - 10) < 1e-9 and abs(two[0] + 10) < 1e-9


def test_margin_is_three_points():
    assert excluded((-2.9, 1.0)) and not excluded((-3.1, 4.0))


def test_missing_policies_are_left_out():
    base = {f"p{i}": 0.4 for i in range(20)}

    def read(run, name, split):
        assert split == "test"
        return {"manner_by": base} if name == "base" or name.startswith("dpo") else None

    found = collect("4B", read)
    assert list(found) == ["DPO"]
    text = table({"4B": found})
    assert text.count(r"\underline") == 4 and "Vanilla" not in text
