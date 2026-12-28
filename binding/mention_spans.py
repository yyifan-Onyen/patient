"""Select exactly K history positions before a question exists.

The gain of an interval is earned only if all its positions survive.
Token and interval rewards are integers. Extra prefixes and suffixes
are never stored. The inference interface receives only two strings.
"""

import itertools
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set(
    "the a an and in on for at to or we it is was by from of about with that has have they as who are this".split()
)
MODES = ("overlap", "tail", "neighbor", "bridge", "chain", "lone")
UNIT = 10000
MINIMUM = -(1 << 56)


@dataclass(frozen=True)
class Mention:
    word: str
    start: int
    end: int
    part: int
    mass: int


def objective(intervals, chosen):
    selected = set(chosen)
    return sum(w for i, j, w in intervals if all(t in selected for t in range(i, j + 1)))


def pack(n, k, intervals):
    """Maximize covered weight; ties prefer skipping, then a shorter last run."""
    assert 1 <= k <= n and sum(abs(v) for _, _, v in intervals) < -MINIMUM // 2
    gain = np.zeros((n, k + 1), dtype=np.int64)
    for a, b, w in intervals:
        assert 0 <= a <= b < n and isinstance(w, int)
        if b - a + 1 <= k:
            gain[b, b - a + 1] += w
    np.cumsum(gain, axis=1, out=gain)
    # gain[t,L] now accounts for all intervals ending at or before t
    # that fit in the L-token run with right endpoint t.
    for t in range(1, n):
        gain[t, 1:] += gain[t - 1, :-1]
    best = np.full((n + 1, k + 1), MINIMUM, dtype=np.int64)
    where = np.zeros((n, k + 1), dtype=np.int32)
    best[0, 0] = 0
    lengths = np.arange(k + 1)
    left = lengths[:, None] - lengths[None, :]
    valid = left >= 0
    for t in range(n):
        # Rows are capacities. Column zero skips this position. Column
        # j>0 reserves j positions and one (possibly fictitious) separator.
        prev = np.maximum(0, t - lengths)
        scores = best[prev[None, :], left] + gain[t]
        scores[~valid] = MINIMUM
        if t + 1 < k:
            scores[:, t + 2 :] = MINIMUM
        where[t] = scores.argmax(1)
        best[t + 1] = scores[lengths, where[t]]
        best[t + 1, t + 2 :] = MINIMUM
    i, j = n, k
    out = []
    while j > 0:
        assert i > 0
        r = int(where[i - 1, j])
        out.extend(range(i - r, i))
        j -= r
        i -= r + 1
    out = sorted(out)
    assert len(set(out)) == len(out) == k and best[n, k] == objective(intervals, out)
    return out, int(best[n, k])


def anchors(text, inventory, offsets):
    """Rank all overlapping spellings. Rare words receive more weight."""
    known = {e[0].casefold() for e in TOKEN.finditer(inventory)} - STOP
    counts = Counter(e[0].casefold() for e in TOKEN.finditer(text))
    start = np.array([a for a, _b in offsets])
    end = np.array([b for _a, b in offsets])
    assert all(b >= a for a, b in offsets)
    assert np.all(np.diff(start) >= 0) and np.all(np.diff(end) >= 0)
    seg = np.cumsum(np.array([c in "\n.!?;" for c in text]))
    for hit in TOKEN.finditer(text):
        key = hit[0].casefold()
        if key not in known or (len(key) == 1 and not key.isnumeric()):
            continue
        a = int(np.searchsorted(end, hit.start(), side="right"))
        b = int(np.searchsorted(start, hit.end(), side="left") - 1)
        assert a <= b < len(offsets)
        frequency = counts[key]
        mass = round(UNIT / frequency**0.5)
        yield Mention(key, a, b, int(seg[hit.start()]), mass)


def proposals(n, matches, mode):
    assert mode in MODES
    spans = []
    for i, m in enumerate(matches):
        # At most one bonus for retaining every subtoken of this occurrence.
        for j in range(m.start, m.end + 1):
            spans.append((j, j, round(m.mass / (m.end - m.start + 1))))
        if mode != "overlap":
            spans.append((m.start, m.end, m.mass))
        if mode in ("tail", "chain") and m.end + 1 < n:
            spans.append((m.start, m.end + 1, round(0.36 * m.mass)))
        if mode == "neighbor":
            for d in range(1, 4):
                if m.start >= d:
                    spans.append((m.start - d, m.start - d, round(m.mass * 0.13 / d)))
                if m.end + d < n:
                    spans.append((m.end + d, m.end + d, round(m.mass * 0.18 / d)))
        if mode not in ("chain", "bridge", "lone"):
            continue
        for q in matches[i + 1 :]:
            distance = q.start - m.end
            if q.part != m.part or distance > 14:
                break
            if q.word == m.word or distance < 1:
                continue
            joint = round(1.7 * (m.mass * q.mass) ** 0.5 / (1.0 + (distance - 1) / 4.0))
            if mode == "lone":
                # Same edge reward split across endpoints, without its intervening words.
                spans.append((m.start, m.end, joint // 2))
                spans.append((q.start, q.end, joint - joint // 2))
            else:
                spans.append((m.start, q.end, joint))
    return spans


def select(history, memory, tokenizer, modes=MODES):
    enc = tokenizer(history, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    h = enc["input_ids"]
    k = len(tokenizer.encode(memory, add_special_tokens=False))
    n = len(h)
    assert k <= n == len(offsets) and k > 0
    seen = tuple(anchors(history, memory, offsets))
    out = {}
    for method in modes:
        spans = proposals(n, seen, method)
        if all(a == b for a, b, _ in spans):
            reward = np.zeros(n, dtype=int)
            for i, _j, w in spans:
                reward[i] += w
            chosen = sorted(np.argsort(-reward, kind="stable")[:k].tolist())
            val = objective(spans, chosen)
        else:
            chosen, val = pack(n, k, spans)
        out[method] = dict(
            tokens=chosen,
            reward=val,
            mentions=sum(all(t in chosen for t in range(m.start, m.end + 1)) for m in seen),
            runs=1 + sum(y != x + 1 for x, y in itertools.pairwise(chosen)),
        )
    return out, dict(anchors=len(seen), length=n, budget=k)


def test():
    rng = np.random.default_rng(84569)
    tested = 0
    for n in range(1, 11):
        for k in range(1, n + 1):
            possible = list(itertools.combinations_with_replacement(range(n), 2))
            for z in range(12):
                intervals = [
                    (*possible[int(rng.integers(len(possible)))], int(rng.integers(-8, 20))) for _ in range(z + 3)
                ]
                chosen, val = pack(n, k, intervals)
                oracle = max(objective(intervals, nodes) for nodes in itertools.combinations(range(n), k))
                assert sorted(chosen) == chosen and val == oracle
                tested += 1
    print("compared to exhaustive search", tested)
    s = "A study group. Morgan chose April and Lee chose June."
    m = "Names: Lee and Morgan. Months: April and June."
    a = list(anchors(s, m, [(j, j + 1) for j in range(len(s))]))
    assert [w.word for w in a] == ["morgan", "april", "lee", "june"]
    for v in MODES:
        idx, _ = pack(len(s), 22, proposals(len(s), a, v))
        assert len(idx) == 22
    print("passed", len(MODES), "policies")


if __name__ == "__main__":
    test()
