"""Bind the entries of a visible unpaired inventory before any question.

A relation entails an association between an entry of each of two lists.
These lists are public. Their pairing is inferred from co-mentions, with
one-to-one assignment only when the list sizes agree. A deterministic
verbalizer operates entirely within the budget of the original inventory.
"""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import retention as suite


@dataclass(frozen=True)
class Lists:
    title: str
    subjects: tuple
    choices: tuple


@dataclass(frozen=True)
class Links:
    title: str
    subjects: tuple
    answers: tuple


def split_list(text):
    words = re.split(r",\s*(?:and\s+)?| and ", text)
    return tuple(w.strip().strip(".") for w in words if w.strip())


def inventory_groups(memory):
    blocks = re.findall(r"^([^\n]+?) E\[([^\]]+)\] V\[([^\]]+)\]$", memory, re.MULTILINE)
    if blocks:
        return [Lists(role, split_list(x), split_list(y)) for role, x, y in blocks]
    # Natural inventories give a shared set of names and several lists
    # of possible properties separated by colon-prefixed headings.
    fields = re.findall(r"(?:^|[.;]\s*)([^.:;\n]+?):\s*([^.;:\n]+)", memory.strip())
    if len(fields) < 2:
        return []
    return [
        Lists(re.sub(r"\s+mentioned$", "", role).strip(), split_list(fields[0][1]), split_list(items))
        for role, items in fields[1:]
    ]


def costs(src, group):
    """Lexicographic-like cost. Prefer a common sentence, then proximity."""
    breaks = np.cumsum([0] + [int(c in ".?!;\n") for c in src])
    tokens = np.cumsum([0] + [int(c.isspace()) for c in src])

    def positions(term):
        return [h.start() for h in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", src, re.IGNORECASE)]

    def gap(ix):
        i, j = ix
        return 100 * abs(int(breaks[i]) - int(breaks[j])) + abs(int(tokens[i]) - int(tokens[j]))

    a = [positions(term) for term in group.subjects]
    b = [positions(term) for term in group.choices]
    return np.array(
        [[min((gap(f) for f in product(left, right)), default=100000) for right in b] for left in a], dtype=int
    )


def solve(src, g, variant="match"):
    costs_here = costs(src, g)
    m, n = costs_here.shape
    if variant == "nearest" or m != n:
        index = costs_here.argmin(1)
    else:
        rr, index = linear_sum_assignment(costs_here)
        assert np.array_equal(rr, np.arange(m))
    if variant == "rotate":
        index = np.roll(index, 1)
    elif variant == "given":
        index = np.arange(m) % n
    else:
        assert variant in ("match", "nearest")
    return Links(g.title, g.subjects, tuple(g.choices[i] for i in index))


def render(links):
    def zipped(g):
        return zip(g.subjects, g.answers, strict=True)

    if len(links) > 1 and all(g.subjects == links[0].subjects for g in links):
        # A short table with one line per entity if the subjects repeat.
        header = ["Name"] + [g.title for g in links]
        rows = list(zip(links[0].subjects, *(g.answers for g in links), strict=True))
        for sep in (", ", ","):
            yield "table", "\n".join(sep.join(r) for r in [header, *rows])
        yield "joint", "\n".join(r[0] + ": " + ", ".join(r[1:]) for r in rows)
    for sep, arrow in (("\n", " = "), ("\n", "="), (";", "=")):
        yield "titled", "\n".join(g.title + ":\n" + sep.join(x + arrow + y for x, y in zipped(g)) for g in links)
    for sep, arrow in (("\n", "="), (";", "="), ("\n", " ")):
        yield "lines", sep.join(x + arrow + y for g in links for x, y in zipped(g))
    # Sharing a value with another subject is explicit in this spelling.
    block = []
    for g in links:
        for y in sorted(set(g.answers)):
            block.append(",".join(x for x, z in zipped(g) if z == y) + "=" + y)
    yield "shared", ";".join(block)


def serialize(src, memory, tokenizer, variant="match"):
    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False)

    original = enc(memory)
    links = [solve(src, g, variant) for g in inventory_groups(memory) if g.subjects and g.choices]
    if links:
        for style, line in render(links):
            ids = enc(line)
            if len(ids) <= len(original):
                return ids, style, links
    return original, "unpaired", links


def development():
    from transformers import AutoTokenizer

    rb = suite.native().rb
    tok = AutoTokenizer.from_pretrained(suite.model(4), local_files_only=True)
    for variant in ("match", "nearest", "rotate", "given"):
        by_case = {}
        by_style = Counter()
        total = Counter()
        for pair in suite.rows("dev"):
            group = by_case.setdefault(pair["scenario"], Counter())
            mem = suite.inventory(pair, rb)
            for key in suite.BRANCHES:
                row = pair[key]
                ids, style, links = serialize(row["history_text"], mem, tok, variant)
                by_style[style] += 1
                total.update(compressed=len(ids), budget=len(tok.encode(mem, add_special_tokens=False)))
                pred = {(g.title, x): y for g in links for x, y in zip(g.subjects, g.answers, strict=True)}
                # The evaluator sees gold facts after serialization.
                for fact in row["facts"]:
                    value = pred.get((fact["relation"].split("-")[-1], fact["entity"]))
                    group.update(total=1, ok=int(value == fact["value"]))
        print(variant, dict(total), dict(by_style), flush=True)
        print({k: (v["ok"], v["total"]) for k, v in by_case.items()})


if __name__ == "__main__":
    development()
