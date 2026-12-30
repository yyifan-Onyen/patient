from analysis.sharpen import distinct
from patientrsi.protocol import K


def test_distinct_counts_within_one_clinician_line():
    assert distinct(["a"] * K + [str(i) for i in range(K)]) == (1 + K) / 2
