"""The frozen bench specification (GOAL §2.2 practices, §4.1 card template and scenarios), read from ocd_bench/spec/."""

import json
from functools import cache
from pathlib import Path
from typing import Any

SPEC_DIR = Path(__file__).resolve().parent / "spec"
FAMILIES = ("R1", "R4", "R5", "R6", "R7", "R8")
NULL = "R0"
# Frozen storage keys for the reference and edited turns, not clinical quality judgments.
GOOD, BAD = "good", "bad"


@cache
def practices() -> dict[str, Any]:
    return json.loads((SPEC_DIR / "practices.json").read_text())


@cache
def template() -> dict[str, Any]:
    return json.loads((SPEC_DIR / "card_template.json").read_text())


@cache
def scenarios() -> dict[str, Any]:
    return json.loads((SPEC_DIR / "scenarios.json").read_text())


def family(fid: str) -> dict[str, Any]:
    for entry in practices()["families"]:
        if entry["id"] == fid:
            return entry
    raise KeyError(fid)


def direction(fid: str) -> int:
    """Expected sign of the reference minus edited patient metric for this family."""
    return int(family(fid)["metric"]["direction"])


def reading(fid: str) -> str:
    return str(family(fid)["metric"]["reading"])


def jargon_terms() -> list[str]:
    return list(family("R7")["jargon_terms"])
