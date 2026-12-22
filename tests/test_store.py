import pytest

from ocd_bench import store


def test_cached_resumes_and_rejects_other_inputs(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"value": 3}

    path = tmp_path / "stage.json"
    assert store.cached(path, {"a": 1}, compute) == {"value": 3}
    assert store.cached(path, {"a": 1}, compute) == {"value": 3}
    assert len(calls) == 1
    with pytest.raises(store.StaleResultError):
        store.cached(path, {"a": 2}, compute)


def test_chunked_runs_only_missing_chunks(tmp_path):
    seen = []

    def compute(part):
        seen.append(list(part))
        return [x * 10 for x in part]

    items = list(range(7))
    assert store.chunked(tmp_path, items, 3, compute) == [x * 10 for x in items]
    assert seen == [[0, 1, 2], [3, 4, 5], [6]]
    (tmp_path / "chunk-00001.json").unlink()  # simulate an interruption after chunks 0 and 2
    seen.clear()
    assert store.chunked(tmp_path, items, 3, compute) == [x * 10 for x in items]
    assert seen == [[3, 4, 5]]


def test_chunked_requires_one_result_per_item(tmp_path):
    with pytest.raises(RuntimeError):
        store.chunked(tmp_path, [1, 2], 2, lambda part: [0])


def test_digest_is_order_independent_for_mappings():
    assert store.digest({"a": 1, "b": [1, 2]}) == store.digest({"b": [1, 2], "a": 1})
    assert store.digest([1, 2]) != store.digest([2, 1])
