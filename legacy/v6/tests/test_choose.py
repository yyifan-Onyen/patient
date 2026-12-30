from analysis.choose import choose


def rows(n):
    return [dict(item_id=f"i{i}", side="a", k=i, seed=i) for i in range(n)]


def test_the_first_full_reward_is_kept_and_only_the_others_draw_again():
    scores = iter([[1.0, 0.5, 0.0, None], [0.0, 1.0], [0.0]])
    asked = []

    def draw(part):
        asked.append([r["item_id"] for r in part])
        return [dict(text=f"{r['item_id']} seed {r['seed']}") for r in part]

    got = choose(rows(4), draw, lambda part, outs: next(scores), tries=3)
    assert asked == [["i0", "i1", "i2", "i3"], ["i1", "i2"], ["i1"]]
    assert [x["reward"] for x in got] == [1.0, 0.5, 1.0, 1.0] and [x["tries"] for x in got] == [1, 3, 2, 1]
    assert got[0]["text"] == "i0 seed 0" and got[1]["text"] == "i1 seed 1" and got[2]["text"] != "i2 seed 2"
