from legacy.v5.patientrsi import scoring


def test_contrast_keeps_top_keep_above_half_and_faithful():
    u_a = [0.9, 0.6, 0.5, 1.0, 0.7]
    ok_a = [True, True, True, False, True]
    u_b = [0.4, 0.5, 0.5, 0.2, 0.1]
    ok_b = [True] * 5
    keep_a, keep_b = scoring.select_contrast(u_a, u_b, ok_a, ok_b, keep=2)
    assert keep_a == [0, 4]  # 1.0 is vetoed as unfaithful, 0.5 is not above half
    assert keep_b == []  # no bad-side reply beats a majority


def test_contrast_ties_keep_lower_index():
    keep_a, _ = scoring.select_contrast([0.75, 0.75, 0.75], [0.25] * 3, [True] * 3, [True] * 3, keep=2)
    assert keep_a == [0, 1]


def test_null_keeps_replies_at_pooled_low_median():
    m_a = [0, 1, 1, 0]
    m_b = [1, 1, 0, 0]
    ok = [True] * 4
    keep_a, keep_b = scoring.select_null(m_a, m_b, ok, ok, keep=2)
    # 8 values, four 0s and four 1s -> low median 0
    assert keep_a == [0, 3]
    assert keep_b == [2, 3]


def test_null_respects_fidelity_and_keep():
    keep_a, keep_b = scoring.select_null([1, 1, 1], [1, 0, 1], [False, True, True], [True, True, True], keep=1)
    assert keep_a == [1]
    assert keep_b == [0]


def test_absolute_scores_need_minimum():
    keep_a, keep_b = scoring.select_absolute([5, 3, 4], [2, 2, 4], [True] * 3, [True, True, False], keep=2, minimum=4)
    assert keep_a == [0, 2]
    assert keep_b == []


def _lazy_equals_full(select, orders_of, trials=3000, keep=2, k=8):
    """Selection over lazily read fidelity flags equals selection over all flags; only reachable replies are read."""
    import random

    rng = random.Random(0)
    for _ in range(trials):
        x_a = [rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, 1, 2, 3, 4, 5]) for _ in range(k)]
        x_b = [rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, 1, 2, 3, 4, 5]) for _ in range(k)]
        valid_a = [rng.random() < 0.9 for _ in range(k)]
        valid_b = [rng.random() < 0.9 for _ in range(k)]
        faithful = {j: rng.random() < 0.7 for j in range(2 * k)}  # reply ids: side a 0..k-1, side b k..2k-1
        full_a = [v and faithful[i] for i, v in enumerate(valid_a)]
        full_b = [v and faithful[k + i] for i, v in enumerate(valid_b)]
        order_a, order_b = orders_of(x_a, x_b, valid_a, valid_b)
        asked: list[int] = []

        def read(ask, asked=asked, faithful=faithful):
            asked.extend(ask)
            return {j: faithful[j] for j in ask}

        known = scoring.lazy_flags([order_a, [k + i for i in order_b]], keep, read)
        lazy_a = [v and known.get(i, False) for i, v in enumerate(valid_a)]
        lazy_b = [v and known.get(k + i, False) for i, v in enumerate(valid_b)]
        assert select(x_a, x_b, lazy_a, lazy_b, keep) == select(x_a, x_b, full_a, full_b, keep)
        assert len(asked) == len(set(asked))  # no reply is read twice
        for order, offset in ((order_a, 0), (order_b, k)):
            reached, found = [], 0
            for i in order:  # the replies a full-information walk would need
                if found == keep:
                    break
                reached.append(offset + i)
                found += faithful[offset + i]
            assert {j for j in asked if offset <= j < offset + k} == set(reached)


def test_lazy_fidelity_contrast_selection_equals_full_read():
    _lazy_equals_full(
        scoring.select_contrast,
        lambda u_a, u_b, v_a, v_b: (scoring.contrast_order(u_a, v_a), scoring.contrast_order(u_b, v_b)),
    )


def test_lazy_fidelity_null_selection_equals_full_read():
    _lazy_equals_full(scoring.select_null, scoring.null_orders)


def test_lazy_fidelity_absolute_selection_equals_full_read():
    _lazy_equals_full(
        lambda s_a, s_b, ok_a, ok_b, keep: scoring.select_absolute(s_a, s_b, ok_a, ok_b, keep, 4.0),
        lambda s_a, s_b, v_a, v_b: (scoring.absolute_order(s_a, v_a, 4.0), scoring.absolute_order(s_b, v_b, 4.0)),
    )
