"""Development revision for anonymous connectors and scope of corrections.

A distance threshold can fail when the syntax expands uniformly. For an
indirect path, require the two connectors to have different nearest values
in one ordered block and to appear again outside that block.
"""

import re
from collections import Counter
from functools import lru_cache
from itertools import combinations

from .alternative import sequence
from .route import OTHER, RETRACT, STOP, Map, nearest, pair, portions, role_sites, sentence
from .rules import target_slot
from .transfer import observed


def competing(history):
    return [s for s in re.findall(r"[^.!?]+[.!?]?", history) if not OTHER.search(s.lower())]


def near_block(align, tags, pos):
    if len(tags) != 2 or len(pos) != 2:
        return False
    a, b = tags
    u, v = pos
    return abs(align[a] - align[u]) < abs(align[a] - align[v]) and abs(align[b] - align[v]) < abs(align[b] - align[u])


def spans(z, pos, role, dist):
    """Propose ordered pairs from repetition, never from a dictionary."""
    banned = STOP | {z[k] for k in pos} | {z[k] for a, b in role for k in range(a, b + 1)}
    count = Counter(z)
    words = [w for w, n in count.items() if w.isalnum() and w not in banned and n >= 2]
    proposals = []
    for x, y in combinations(words, 2):
        if count[x] != count[y]:
            continue
        ix = [i for i, w in enumerate(z) if w in (x, y)]
        blocks = list(zip(ix[::2], ix[1::2], strict=True))
        if any(z[a] == z[b] for a, b in blocks):
            continue
        for k, block in enumerate(blocks):
            if not near_block(dist, block, pos):
                continue
            # Compare the connecting phrase with both endpoints erased.
            # A word repeated in the frame itself is a poor identifier.
            link = [(a < b, z[min(a, b) + 1 : max(a, b)]) for a, b in zip(block, pos, strict=True)]
            if link[0] != link[1]:
                continue
            values = [z[i] for i in block]
            outside = [j for u, segment in enumerate(blocks) if u != k for j in segment]
            result = []
            costs = []
            for a, b in role:
                m = outside[nearest(dist, (a, b), outside)]
                result.append(values.index(z[m]))
                costs.append(abs(0.5 * (dist[a] + dist[b]) - dist[m]))
            cost = sum(abs(dist[i] - dist[j]) for i, j in zip(pos, block, strict=True)) + min(costs)
            proposals.append((cost, result, costs))
    return min(proposals, key=lambda q: q[0]) if proposals else None


def interpret(text, q, v):
    vals = pair(text, q, v)
    if len(vals) != 2:
        return None
    z = sequence(text)
    role = role_sites(z, target_slot(q))
    if not role:
        return None
    dist = portions(tuple("," if w in ("and", "while", "but", "whereas") else w for w in z))
    eq = [i + 1 for i, w in enumerate(z[:-1]) if w == "="]
    pos = eq if tuple(z[i] for i in eq) == vals else [z.index(w) for w in vals]
    if pos[0] >= pos[1]:
        return None
    direct = nearest(dist, role[0], pos)
    path = spans(z, pos, role, dist)
    flip = int(bool(RETRACT.search(text.lower())))
    if path is None:
        return Map(vals, direct, direct, direct, flip, 0, len(role))
    _, options, costs = path
    own = min(range(len(role)), key=lambda j: (bool(OTHER.search(sentence(z, role[j][0]))), costs[j]))
    return Map(vals, direct, options[0], options[own], flip, len(options), len(role))


@lru_cache(maxsize=20000)
def recover(history, turn, local):
    q, v = observed(turn)
    selected = " ".join(s.strip() for s in competing(history)) if local else history
    doc = interpret(selected, q, v)
    return doc or Map((), 0, 0, 0, 0, 0, 0)


def audit():
    from .route_fit import public, public_plan

    rules, table = public_plan()
    prompts, cells = public()
    for local in (False, True):
        changed = Counter()
        for q, c in zip(prompts, cells, strict=True):
            z = recover(q.history, q.turn, local)
            for k, p in enumerate(rules):
                w = c.possible[c.row ^ table[c.group][k]]
                if z.predict(p) != w:
                    changed[p] += 1
        print("training behavior differences", local, dict(changed))
    from .route_eval import item, policies
    from .task import cases

    chosen = policies()[0]
    for cond in ("main", "paraphrase", "rename", "aside", "reverse-aside"):
        rows = cases("dev", paraphrase=cond == "paraphrase")
        for local in (False, True):
            errors = Counter()
            out = []
            examples = []
            for i, r in enumerate(rows):
                text = item(r["history"], cond, i // 4)
                z = recover(text, r["turn"], local)
                ans = z.predict(chosen)
                out.append(ans == r["target"])
                if not out[-1]:
                    errors[r["level"], z.paths] += 1
                    if len(examples) < 1 and local:
                        examples.append((r["target"], z, text[:214], r["turn"]))
            joint = sum(all(out[i : i + 4]) for i in range(0, len(out), 4))
            print(cond, local, joint, errors, examples)


if __name__ == "__main__":
    audit()
