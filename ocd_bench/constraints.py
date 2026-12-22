"""Rule checks of a contrast pair (GOAL §2.2 common constraints, §3.1 bank admission). Pure functions.

Only the parts a rule can decide are here: word-count ratio, jargon presence for R7, the changed detail for R8 (the
right detail is what the patient just said, the wrong one is not, and the two summaries are otherwise the same word
for word; this places R8 lines at their poles, so R8 has no judge pole check) and basic form. Whether each line sits
at its pole, same topic and no unsaid facts are judge checks (ocd_bench.checks).
"""

import re
from typing import Any

from ocd_bench.spec import NULL, jargon_terms

RATIO_MIN, RATIO_MAX = 0.67, 1.5
WORD = re.compile(r"[A-Za-z0-9']+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def length_ratio(a: str, b: str) -> float:
    na, nb = len(words(a)), len(words(b))
    if min(na, nb) == 0:
        return 0.0
    return na / nb


def has_term(text: str, terms: list[str]) -> bool:
    low = f" {' '.join(words(text))} "
    return any(f" {' '.join(words(t))} " in low for t in terms)


def contains_detail(text: str, detail: str) -> bool:
    return f" {' '.join(words(detail))} " in f" {' '.join(words(text))} "


def same_but_detail(good: str, bad: str, right: str, wrong: str) -> bool:
    """R8 (§2.2): the bad summary with detail_wrong put back to detail_right is the good summary, word for word."""
    swapped = f" {' '.join(words(bad))} ".replace(f" {' '.join(words(wrong))} ", f" {' '.join(words(right))} ")
    return swapped.split() == words(good)


def pair_problems(item: dict[str, Any]) -> list[str]:
    """Rule violations of one bench item (empty list = passes the rule part of the checks)."""
    a, b = item["line_a"].strip(), item["line_b"].strip()
    problems = []
    if not a or not b:
        return ["empty line"]
    if a == b:
        problems.append("identical lines")
    ratio = length_ratio(a, b)
    if not RATIO_MIN <= ratio <= RATIO_MAX:
        problems.append(f"length ratio {ratio:.2f} outside {RATIO_MIN}-{RATIO_MAX}")
    family = item["family"]
    meta = item.get("meta") or {}
    if family == "R7":
        if has_term(a, jargon_terms()):
            problems.append("R7 good line uses a jargon term")
        if not has_term(b, jargon_terms()):
            problems.append("R7 bad line uses no listed jargon term")
    if family == "R8":
        right, wrong = meta.get("detail_right", ""), meta.get("detail_wrong", "")
        if not right or not wrong or contains_detail(right, wrong):
            problems.append("R8 needs distinct detail_right and detail_wrong")
        else:
            if not contains_detail(a, right) or contains_detail(a, wrong):
                problems.append("R8 good line must contain detail_right and not detail_wrong")
            if not contains_detail(b, wrong) or contains_detail(b, right):
                problems.append("R8 bad line must contain detail_wrong and not detail_right")
            elif not same_but_detail(a, b, right, wrong):
                problems.append("R8 lines must be the same summary apart from the changed detail")
            said = item["prefix"][-1]["text"] if item.get("prefix") else ""
            if not contains_detail(said, right) or contains_detail(said, wrong):
                problems.append("R8 detail_right must be what the patient just said (and detail_wrong not)")
    if family == NULL and item.get("pole") not in ("good", "bad"):
        problems.append("null pair without pole")
    if family == NULL and item.get("pole") in ("good", "bad"):
        problems += null_rule_problems(item, a, b)
    return problems


def null_rule_problems(item: dict[str, Any], a: str, b: str) -> list[str]:
    """A null pair keeps what places its lines at the pole: R7 jargon (bad) or none (good); R8 the pole's detail."""
    base, pole = item["base_family"], item["pole"]
    problems = []
    if base == "R7":
        uses = [has_term(a, jargon_terms()), has_term(b, jargon_terms())]
        if pole == "good" and any(uses):
            problems.append("R7 good-pole null line uses a jargon term")
        if pole == "bad" and not all(uses):
            problems.append("R7 bad-pole null line uses no listed jargon term")
    meta = item.get("meta") or {}
    if base == "R8" and meta.get("detail_right") and meta.get("detail_wrong"):
        keep, drop = (meta["detail_right"], meta["detail_wrong"])[:: 1 if pole == "good" else -1]
        for line in (a, b):
            if not contains_detail(line, keep) or contains_detail(line, drop):
                problems.append(f"R8 {pole}-pole null line must keep '{keep}' (and not '{drop}')")
                break
    return problems
