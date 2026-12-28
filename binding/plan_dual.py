"""Choose one answer per schedule and bound the best joint expected utility.

The daily posterior and all calendar rules come unchanged from plan_counts.
The sweep below averages edge max-marginals. It needs no label or partner at
test time. All answers for one question share the same input summary.
"""

import numpy as np

from . import plan_counts as counts
from . import plan_graph as graph

PRICE = 2.25
LIMIT = 16
NAMES = (
    "Mode",
    "Price",
    "Marginal",
    "Product",
    "Quantile",
    "Greedy",
    "Local cap",
    "Joint six",
    "Bounded six",
    "Raw",
    "Weighted endpoint",
)
# Initial upper, star, final upper, base, sweep, achieved, mass, passes, tight.
LOG = ("edge", "star", "upper", "base", "greedy", "achieved", "mass", "rounds", "tight")


def comonotone(g, node):
    """A shared uniform variate for the two categorical marginals."""
    upper = node.cumsum(1)
    lower = upper - node
    hi = np.minimum(upper[g.u, :, None], upper[g.v, None, :])
    lo = np.maximum(lower[g.u, :, None], lower[g.v, None, :])
    same = np.maximum(0, hi - lo)
    # The total possible diagonal probability is attained in every ordered
    # threshold dichotomy, not necessarily for four-category agreement.
    return same


def incidence(g):
    assert g.edges and g.degree
    order = np.empty((g.n, g.degree), int)
    for nodes, edges in g.schedule:
        order[nodes] = edges
    return order


def improve(g, pay, order, initial, check=False, limit=LIMIT):
    """Averaging sweep preserving the score of every complete assignment.

    On each incident edge subtract half the discrepancy between its
    max-marginal and the mean at that node. This operation is simultaneous.
    Bounds are given on the mean over edges, before cohort normalization.
    """
    assert pay.shape == (g.edges, 4, 4) and limit > 0
    labels = initial.copy()
    work = pay
    low = graph.value(g, pay, labels)
    upper = relaxed = float(pay.max((1, 2)).mean())
    n = 0

    def consider(action):
        nonlocal low, labels
        score = graph.value(g, pay, action)
        if score > low + 1.0e-12:
            labels = action.copy()
            low = score

    for i in range(limit):
        row, col = work.max(2), work.max(1)
        common = np.concatenate((row, col))[order].mean(1)
        star = float(common.max(1).mean())
        if i == 0:
            initial_star = star
            if check:
                assert abs(star - graph.star(g, pay)) < 1e-10
        assert low <= star + 1e-10 and star <= upper + 1e-10
        upper = min(upper, star)
        candidate = common.round(12).argmax(1)
        consider(candidate)
        n = i + 1
        if upper - low < 1e-10:
            break
        new = work + 0.5 * ((common[g.u] - row)[:, :, None] + (common[g.v] - col)[:, None, :])
        if check:
            for fixed in (labels, initial, candidate):
                assert abs(graph.value(g, new, fixed) - graph.value(g, pay, fixed)) < 1.0e-9
            chk = new.max((1, 2)).mean()
            assert low <= chk + 1.0e-10 and chk <= star + 1.0e-10
        work = new
    if upper - low > 1.0e-10:
        upper = min(upper, float(work.max((1, 2)).mean()))
        # Complete a partial consensus by feasible point moves on the true payoff.
        if not np.array_equal(candidate, initial):
            consider(graph.assign(g, pay, candidate, keep_history=check))
        if not np.array_equal(labels, initial) and not np.array_equal(labels, candidate):
            consider(graph.assign(g, pay, labels, keep_history=check))
    assert low <= upper + 1e-10
    return labels, (relaxed, initial_star, upper, low, n)


def solve(g, edge, mode, price, order, check=False):
    pay = graph.utility(edge, price)
    single = graph.endpoint(g, pay, mode)
    greedy = graph.assign(g, pay, mode, keep_history=check)
    first = greedy.copy()
    if graph.value(g, pay, single) > graph.value(g, pay, greedy) + 1.0e-12:
        first = graph.assign(g, pay, single, keep_history=check)
    selected, stat = improve(g, pay, order, first, check=check)
    raw, star, upper, achieved, n = stat
    base = graph.value(g, pay, mode)
    easy = graph.value(g, pay, greedy)
    assert base <= easy + 1.0e-10 and easy <= achieved + 1.0e-10 and achieved <= upper + 1.0e-10
    log = [raw, star, upper, base, easy, achieved, float(pay.sum() / g.edges), n, int(upper - achieved <= 1e-9)]
    return selected, single, greedy, log


def infer(summary, start, g, fitted, check=False):
    """All comparisons receive the very same learned one-plan probabilities."""
    p = counts.posterior(summary, fitted["regular"]["params"])
    table = np.empty((len(NAMES), g.n, 2), dtype=np.uint8)
    analysis = []
    order = incidence(g) if g.edges else None
    for q in (0, 1):
        node, edge = graph.beliefs(g, start, p, q)
        mode = node.argmax(1)
        if not g.edges:
            table[:, :, q] = mode
            analysis.append(None)
            continue
        prod = node[g.u, :, None] * node[g.v, None, :]
        common = comonotone(g, node)
        if check:
            for mat in (edge, prod, common):
                np.testing.assert_allclose(mat.sum(2), node[g.u], atol=1.0e-11, rtol=0)
                np.testing.assert_allclose(mat.sum(1), node[g.v], atol=1.0e-11, rtol=0)
        selected, marginal, simple, info = solve(g, edge, mode, PRICE, order, check)
        regular = graph.utility(edge)
        six, endpoint, base, second = solve(g, edge, mode, graph.CHANGED, order, check)
        plain = solve(g, edge, mode, 1.0, order, check)
        values = {
            "Mode": mode,
            "Price": selected,
            "Marginal": marginal,
            "Product": solve(g, prod, mode, PRICE, order, check)[0],
            "Quantile": solve(g, common, mode, PRICE, order, check)[0],
            "Greedy": simple,
            "Local cap": graph.assign(g, regular, mode, check, True),
            "Joint six": base,
            "Bounded six": six,
            "Raw": plain[0],
            "Weighted endpoint": endpoint,
        }
        assert tuple(values) == NAMES
        table[:, :, q] = np.stack(list(values.values()))
        analysis.append([info, second, plain[-1]])
    return table, analysis
