"""Sharp finite-sample bounds on fixed contrasts when some readings change.

One row is (recorded score difference, lowest, highest) in integer units.
Readings can be coupled arbitrarily *within* a row. They must be free to vary
independently across rows in the Cartesian-product sense. No probability
model, exchangeability or independence of observed scores is assumed.
"""

from itertools import combinations, permutations, product
from math import isclose


def upper_order(increments):
    """Prefix sums of the largest k nonnegative increments, including k=0."""
    values = [0]
    for value in sorted(increments, reverse=True):
        assert value >= 0
        values.append(values[-1]+value)
    return values


def reach(differences, unit):
    """Row bounds include the recorded solution. All input rows have equal weight."""
    n = len(differences)
    assert isinstance(unit, int) and unit > 0 and n > 1
    assert all(len(row) == 3 and all(isinstance(v, int) for v in row) for row in differences)
    assert all(-unit <= low <= base <= high <= unit for base, low, high in differences)
    total = sum(row[0] for row in differences)
    down = upper_order(d-low for d, low, _ in differences)
    up = upper_order(h-d for d, _, h in differences)
    # For deletion the denominator changes with the number removed.
    ranked = sorted([d for d, _, _ in differences])
    sums = [0]
    for d in ranked:
        sums.append(sums[-1]+d)
    windows = []
    delete = []
    lost = excluded = None
    for k in range(n+1):
        left, right = total-down[k], total+up[k]
        windows.append([left/(n*unit), right/(n*unit)])
        if left <= 0 and lost is None:
            lost = k
        if k < n:
            delete.append([sums[n-k]/((n-k)*unit), (total-sums[k])/((n-k)*unit)])
            if sums[n-k] <= 0 and excluded is None:
                excluded = k
    # An optimistic certificate uses the fewest successful verifications
    # needed to keep the gap positive for every still-open row.
    assured = next((k for k in range(n+1) if total-down[-1]+down[k] > 0), None)
    return dict(n=n, unit=unit, value=total/(n*unit), envelope=windows, deletion=delete,
                first_erasure=lost, first_exclusion=excluded, minimum_confirmed=assured,
                harmful=sum(d > low for d, low, _ in differences),
                useful=sum(d < high for d, _, high in differences))


def check():
    from random import Random
    rng = Random(8577)
    count = 0
    for n in range(2, 7):
        for _ in range(31):
            row = []
            for _i in range(n):
                lo, x, hi = sorted(rng.choices(range(-7, 8), k=3))
                row.append((x, lo, hi))
            result = reach(row, 7)
            best = None
            for k in range(n+1):
                vals, omit, guaranteed = [], [], []
                for chosen in combinations(range(n), k):
                    diffs = [v for v in product(*(row[i] if i in chosen else (r[0],)
                                                  for i, r in enumerate(row)))]
                    vals.extend(sum(z)/(n*7) for z in diffs)
                    if k != n:
                        omit.append(sum(r[0] for i, r in enumerate(row) if i not in chosen) / ((n-k)*7))
                    guaranteed.append(sum(r[0] if i in chosen else r[1] for i, r in enumerate(row)))
                if best is None and max(guaranteed) > 0:
                    best = k
                for series, bounds in ((vals, "envelope"), (omit, "deletion")):
                    if series:
                        assert [min(series), max(series)] == result[bounds][k]
                        count += 1
            assert best == result["minimum_confirmed"]
            assert result["first_erasure"] == next(
                (k for k, (v, _) in enumerate(result["envelope"]) if v <= 0), None
            )
    for arg in permutations([(2, -2, 3), (3, 0, 3), (-1, -2, -1)]):
        r = reach(arg, 3)
        assert isclose(r["value"], 4/9) and r["first_erasure"] == 1
        assert r["first_exclusion"] == r["minimum_confirmed"] == 2
    print("Verified independent extrema on", count, "exact ranges.")


if __name__ == "__main__":
    check()
