"""Find a short span of evidence, then ask what the speaker corrected.

This is an engineered parser for the explicit notes. It knows that the
record has two values, a possible key, and a correction that may retract
the key. Only the patient's own statements about that key trigger a flip.
"""

import re
from dataclasses import replace
from functools import lru_cache

from .alternative import score, sequence
from .relative_path import competing, interpret
from .route import RETRACT, STOP
from .rules import target_slot
from .transfer import observed

RESERVED = STOP.difference(("one", "two", "three"))

LEXICON = re.compile(
    r"\b(?:key|mapping|mark|entry|entrie|code|heading|legend|link|binding|column|symbol|label|association|tag|row)s?\b",
    flags=re.I,
)


def in_scope(parts):
    return any(LEXICON.search(s) and RETRACT.search(s.lower()) for s in parts)


def candidate(history, q, value):
    """Maximize frame agreement, preferring a short sufficient window."""
    sentences = competing(history)
    parts = [s for s in sentences if not in_scope((s,))]
    role = target_slot(q)
    options = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts) + 1):
            window = " ".join(s.strip() for s in parts[i:j])
            if value not in window.lower() or role not in window.lower():
                continue
            words = sequence(window)
            if words.count(value) != 1:
                continue
            doc = interpret(window, q, value)
            if not doc or any(t in RESERVED or words.count(t) != 1 for t in doc.values):
                continue
            cost = (score(words, *doc.values), doc.paths > 0, -len(words))
            options.append((cost, doc))
    if not options:
        return sentences, None
    return sentences, max(options, key=lambda z: z[0])[1]


@lru_cache(24000)
def reader(history, turn, narrow, scoped):
    q, value = observed(turn)
    if narrow:
        parts, doc = candidate(history, q, value)
    else:
        parts = competing(history)
        doc = interpret(" ".join(x.strip() for x in parts), q, value)
    if doc is None:
        return None
    flip = in_scope(parts) if scoped else any(RETRACT.search(s.lower()) for s in parts)
    return replace(doc, reverse=int(flip))


def trial():
    from .route_eval import item, policies
    from .route_revision import EXTRA
    from .task import cases

    rule = policies()[0]
    for part in ("train", "tune", "dev"):
        for cond in ("main", "paraphrase", "rename", "reverse-aside", *EXTRA, "neutral", "change"):
            if part != "dev" and cond != "main":
                continue
            rows = cases(part, paraphrase=cond == "paraphrase")
            totals = []
            errors = []
            for narrow, scoped in ((False, False), (False, True), (True, False), (True, True)):
                hits = []
                for i, r in enumerate(rows):
                    h = item(r["history"], cond, i // 4)
                    if cond in EXTRA or cond in ("neutral", "change"):
                        y = "unrelated-" + ("neutral" if cond == "neutral" else "flip")
                        msg = EXTRA[cond] if cond in EXTRA else EXTRA[y].replace("two", "my")
                        h = f"{msg} {h}" if (i // 4) % 2 else f"{h} {msg}"
                    z = reader(h, r["turn"], narrow, scoped)
                    hits.append(z is not None and z.predict(rule) == r["target"])
                    if not hits[-1] and narrow and scoped and not errors:
                        errors.append((h, z, r["target"]))
                totals.append(sum(all(hits[i : i + 4]) for i in range(0, len(hits), 4)))
            print(part, cond, totals, errors)


if __name__ == "__main__":
    trial()
