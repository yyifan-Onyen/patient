"""Choose answers on possible schedules using only the record at hand.

An edge exchanges one pair of dates in the same block. The joint posterior
over answers on an edge uses a common latent set of activity days. The
independent control uses exactly the same marginal probabilities.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from . import plan_counts as fit

CHANGED = 6.0
SWEEPS = 3
TOLERANCE = 0.01
LABELS = np.arange(4)
NAMES = (
    "Nonempty",
    "Majority",
    "Constant",
    "Mean count",
    "Mode",
    "Risk",
    "Separate",
    "Independent",
    "Together",
    "Unweighted",
    "Capped",
    "Capped independent",
    "Reverse",
    "Capped reverse",
)


def classes(weekend):
    assert len(weekend) == 14
    groups = tuple(
        tuple(i for i, w in enumerate(weekend) if i // 7 == j and w == s) for j, s in product(range(2), (False, True))
    )
    assert tuple(map(len, groups)) == (5, 2, 5, 2)
    return groups


@dataclass(frozen=True)
class Graph:
    suffix: np.ndarray
    index: dict
    u: np.ndarray
    v: np.ndarray
    stay: np.ndarray
    move: np.ndarray
    colors: np.ndarray
    schedule: tuple
    degree: int

    @property
    def n(self):
        return len(self.index)

    @property
    def edges(self):
        return len(self.u)


@lru_cache(maxsize=360)
def topology(weekend, numbers):
    parts = classes(weekend)
    cols = [list(combinations(ix, m)) for ix, m in zip(parts, numbers, strict=True)]
    order = [sum(1 << k for block in row for k in block) for row in product(*cols)]
    index = {z: i for i, z in enumerate(sorted(order))}
    a = np.array(list(index), int)
    suffix = (a[:, None] & (1 << np.arange(14))) != 0
    width = np.zeros(14, int)
    edge = []
    for ids in parts:
        width[list(ids)] = np.arange(len(ids))
        for h, j in combinations(ids, 2):
            for x in np.flatnonzero(suffix[:, h] & ~suffix[:, j]):
                shift = (1 << h) | (1 << j)
                y = index[a[x] ^ shift]
                edge.append((x, y, h + 16, j + 16))
    u, v, i, j = np.array(edge, int).reshape(-1, 4).T
    colors = (suffix @ width) % 5
    assert np.all(colors[u] != colors[v])
    degree = sum((len(s) - k) * k for s, k in zip(parts, numbers, strict=True))
    k = len(index)
    assert k <= 400 and k * degree == 2 * len(u)
    assert np.all(np.bincount(np.r_[u, v], minlength=k) == degree)
    groups = []
    for color in range(5):
        nodes = np.flatnonzero(colors == color)
        if len(nodes) == 0 or degree == 0:
            continue
        left = np.flatnonzero(colors[u] == color)
        right = np.flatnonzero(colors[v] == color)
        edges = np.r_[left, right + len(u)]
        own = np.r_[u[left], v[right]]
        pos = np.argsort(own, kind="stable")
        assert np.array_equal(own[pos], np.repeat(nodes, degree))
        groups.append((nodes, edges[pos].reshape(len(nodes), degree)))
    return Graph(suffix, index, u, v, i, j, colors, tuple(groups), degree)


def identify(diary):
    w = diary.summary.weekend[-14:]
    bits = diary.planned[-14:]
    numbers = tuple(sum(bits[i] for i in part) for part in classes(w))
    vertex = sum(1 << j for j, x in enumerate(bits) if x)
    g = topology(w, numbers)
    return g, g.index[vertex]


def plans(g, initial):
    assert len(initial) == 16
    first = np.broadcast_to(initial, (g.n, 16))
    return np.column_stack((first, g.suffix)).astype(bool)


def bucket(count, n, q):
    if q == 0:
        return np.where(n == 0, 3, (4 * count >= n).astype(int) + (2 * count > n))
    assert q == 1
    return (count >= 4).astype(int) + (count >= 7)


def beliefs(g, initial, p, q):
    """Return all one-plan and coupled two-plan answer probabilities."""
    assert p.shape == (30,) and p.min() >= 0 and p.max() <= 1
    mask = plans(g, initial)
    n = int(mask[0, -14:].sum())
    used = mask & fit.WINDOW if q == 0 else ~mask
    label = bucket(np.arange(31), n, q)
    node = fit.pmf(used * p) @ np.eye(4)[label]
    none = 0.0 if q == 0 else float((1 - p).prod())
    node[:, 0] -= none
    node[:, 3] += none
    assert node.min() >= -1.0e-11 and np.max(abs(node.sum(1) - 1)) < 1.0e-11
    node = np.clip(node, 0.0, 1.0)
    rest = used[g.u] & used[g.v]
    # The plans at the two endpoints differ in one day of the subtotal.
    # Swapping planned dates also swaps membership of the unplanned subtotal.
    a, b = (g.stay, g.move) if q == 0 else (g.move, g.stay)
    common = fit.pmf(rest * p)
    edge = np.zeros((g.edges, 4, 4))
    for x, y in product((0, 1), repeat=2):
        mass = (p[a] if x else 1.0 - p[a]) * (p[b] if y else 1.0 - p[b])
        bucket_id = 4 * label[x : x + 30] + label[y : y + 30]
        edge += mass[:, None, None] * (common[:, :30] @ np.eye(16)[bucket_id]).reshape(-1, 4, 4)
    edge[:, 0, 0] -= none
    edge[:, 3, 3] += none
    assert edge.min(initial=0.0) >= -1.0e-11
    edge = np.clip(edge, 0.0, 1.0)
    assert np.max(abs(edge.sum(2) - node[g.u]), initial=0.0) < 1.0e-10
    assert np.max(abs(edge.sum(1) - node[g.v]), initial=0.0) < 1.0e-10
    return node, edge


def utility(mass, weight=CHANGED):
    return mass * np.where(np.eye(4, dtype=bool), 1.0, weight)


def value(g, pay, actions):
    if not g.edges:
        return 0.0
    return float(pay[np.arange(g.edges), actions[g.u], actions[g.v]].mean())


def star(g, pay):
    """Each center has to pick a common answer for all incident edges."""
    best = np.zeros((g.n, 4))
    np.add.at(best, g.u, pay.max(2))
    np.add.at(best, g.v, pay.max(1))
    return float(best.max(1).sum() / (2 * g.edges))


def permitted(labels, nodes, idx, dest, doubled, best, delta, left):
    neighbor = labels[dest[idx]]
    local = doubled[idx, :, neighbor]
    same = np.where(neighbor[:, :, None] == LABELS, local, 0.0).sum(1)
    rows = np.arange(len(nodes))
    charge = same[rows, labels[nodes]] - same[rows, best]
    # Credit improvements, then try positive costs by descending benefit per unit.
    active = delta > 1.0e-11
    free = active & (charge <= 0)
    balance = left - charge[free].sum()
    take = free.copy()
    possible = np.flatnonzero(active & (charge > 0))
    order = possible[np.argsort(-np.round(delta[possible] / charge[possible], 8), kind="stable")]
    for i in order:
        if charge[i] <= balance + 1.0e-13:
            balance -= charge[i]
            take[i] = True
    assert abs(left - charge[take].sum() - balance) < 1.0e-9 and balance >= -1.0e-10
    return take, balance


def assign(g, pay, base, keep_history=False, constrained=False, reverse=False):
    """Parallel exact best responses in each of five independent sets."""
    labels = base.copy()
    if g.degree == 0:
        return labels
    doubled = np.concatenate([pay, pay.swapaxes(1, 2)], axis=0)
    dest = np.r_[g.v, g.u]
    prev = value(g, pay, labels)
    hist = [prev]
    if constrained:
        unchanged = pay * np.eye(4)
        start = value(g, unchanged, labels)
        cap = TOLERANCE * unchanged.sum()
        left = cap
    for _ in range(SWEEPS):
        improved = False
        for nodes, idx in g.schedule[::-1] if reverse else g.schedule:
            # Scores at all nodes of the same color depend only on other colors.
            score = doubled[idx, :, labels[dest[idx]]].sum(1)
            current = labels[nodes]
            best = np.round(score, 12).argmax(1)
            delta = score[np.arange(len(nodes)), best] - score[np.arange(len(nodes)), current]
            accept = delta > 1.0e-11
            if not accept.any():
                continue
            if constrained:
                accept, left = permitted(labels, nodes, idx, dest, doubled, best, delta, left)
                if not accept.any():
                    continue
            improved = True
            labels[nodes[accept]] = best[accept]
            if keep_history:
                obj = value(g, pay, labels)
                assert abs(obj - hist[-1] - delta[accept].sum() / g.edges) < 1.0e-10
                hist.append(obj)
        if not improved:
            break
    if constrained:
        end = value(g, unchanged, labels)
        assert (start - end) * g.edges <= cap + 1.0e-8
        assert abs((start - end) * g.edges + left - cap) < 1.0e-8
    assert value(g, pay, labels) >= prev - 1.0e-10
    return labels


def endpoint(g, pay, base):
    """Give each plan independent credit for one correct answer."""
    if not g.edges:
        return base.copy()
    a = np.zeros((g.n, 4))
    np.add.at(a, g.u, pay.sum(2))
    np.add.at(a, g.v, pay.sum(1))
    return a.argmax(1)


def infer(summary, start, g, fitted, verify=False):
    """Does not receive a person's actual second plan or a hidden partner id."""
    p = fit.posterior(summary, fitted["regular"]["params"])
    constant = fit.posterior(summary, fitted["constant"]["params"])
    visible = np.array(summary.calendar)
    nonempty = np.where(visible >= 0, visible, np.array(summary.report) > 0)
    all_plans = plans(g, start)
    intent = all_plans[0, -14:].sum()
    outputs = []
    audit = []
    for q in (0, 1):

        def answer(prob, q=q):
            indicator = all_plans & fit.WINDOW if q == 0 else ~all_plans
            k = (indicator * prob).sum(1)
            y = bucket(k, int(intent), q)
            return y if q == 0 or prob.sum() > 0 else np.full(g.n, 3)

        node, edge = beliefs(g, start, p, q)
        mode = node.argmax(-1)
        # Threshold the expected count at the midpoint between the two adjacent
        # integers. Break an exact half upward in the same way on each plan.
        used = all_plans & fit.WINDOW if q == 0 else ~all_plans
        estimate = bucket(np.floor((used * p).sum(1) + 0.5), int(intent), q)
        if q == 1 and node[0, 3] > 0.5:
            estimate[:] = 3
        pay = utility(edge)
        alt = utility(node[g.u, :, None] * node[g.v, None, :])
        chosen = {
            "Nonempty": answer(nonempty),
            "Majority": answer(p >= 0.5),
            "Constant": beliefs(g, start, constant, q)[0].argmax(1),
            "Mean count": estimate,
            "Mode": mode,
            "Risk": endpoint(g, pay, mode),
            "Separate": endpoint(g, alt, mode),
            "Independent": assign(g, alt, mode, verify),
            "Together": assign(g, pay, mode, verify),
            "Unweighted": assign(g, edge, mode, verify),
            "Capped": assign(g, pay, mode, verify, True),
            "Capped independent": assign(g, alt, mode, verify, True),
            "Reverse": assign(g, pay, mode, verify, False, True),
            "Capped reverse": assign(g, pay, mode, verify, True, True),
        }
        assert tuple(chosen) == NAMES
        if verify:
            np.testing.assert_allclose(
                alt.sum((1, 2)), 1 + (CHANGED - 1) * (1 - (node[g.u] * node[g.v]).sum(-1)), atol=1.0e-11
            )
            assert np.array_equal(mode, assign(g, node[g.u, :, None] * node[g.v, None, :], mode, True))
        out = {name: labels.tolist() for name, labels in chosen.items()}
        outputs.append(out)
        if g.edges:
            relaxed = float(pay.max((1, 2)).mean())
            upper = star(g, pay)
            assert upper <= relaxed + 1.0e-10
            proposed = value(g, pay, chosen["Together"])
            base = value(g, pay, mode)
            uniform = value(g, edge, chosen["Unweighted"])
            assert upper >= proposed - 1.0e-10 and proposed >= base - 1.0e-10
            audit.append(
                dict(
                    edges=relaxed,
                    upper=upper,
                    base=base,
                    policy=proposed,
                    capped=value(g, pay, chosen["Capped"]),
                    uniform=uniform,
                    ordinary=value(g, edge, mode),
                    weight=float(pay.sum() / g.edges),
                )
            )
        else:
            audit.append(None)
    answers = {method: np.array([o[method] for o in outputs]).T for method in NAMES}
    return answers, audit


def read(diary, fitted, verify=False):
    g, k = identify(diary)
    pred, audit = infer(diary.summary, diary.planned[:16], g, fitted, verify)
    return {m: x[k].tolist() for m, x in pred.items()}, audit
