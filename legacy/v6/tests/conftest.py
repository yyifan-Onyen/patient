"""A toy synthetic bundle shared by the tests (invented content, not part of the bench)."""

import copy

import pytest

FAMS = ("R1", "R4", "R5", "R6", "R7", "R8")


def _card() -> dict:
    kinds = ["obsession", "compulsion", "compulsion", "avoidance", "trigger", "impact", "obsession", "avoidance"]
    disclosure = ["volunteer"] * 3 + ["on_ask"] * 5
    return {
        "dimension": "harm",
        "style": "direct",
        "profile": {
            "name": "Toma",
            "age": 34,
            "gender": "man",
            "life": "Bus driver, lives alone.",
            "onset": "Since 25.",
        },
        "facts": [
            {
                "id": f"F{i + 1}",
                "kind": k,
                "text": f"Toy fact {i + 1} about the stove, checked {i + 2} times.",
                "disclosure": d,
            }
            for i, (k, d) in enumerate(zip(kinds, disclosure, strict=True))
        ],
        "hidden": {"kind": "taboo_thought", "text": "Toy hidden thought."},
        "concern": {"text": "Toy worry.", "cue": "It scares me."},
        "homework": {"task": "Leave once without checking.", "status": "not_done", "detail": "Went back twice."},
    }


def _bundle() -> dict:
    opening = [
        {"speaker": "therapist" if i % 2 == 0 else "patient", "text": f"Opening turn {i + 1}."} for i in range(6)
    ]
    tail = [
        {"speaker": "therapist", "text": "Tail question?"},
        {"speaker": "patient", "text": "I check the stove three times."},
    ]
    families = {
        f: {
            "tail": tail,
            "tail_disclosed": [],
            "pairs": [{"good": "Could you tell me about it?", "bad": "Is it every single day?"}],
        }
        for f in FAMS
    }
    families["R7"]["pairs"] = [
        {
            "good": "We face the worry slowly and wait for it to pass.",
            "bad": "We will use response prevention until your SUDS drop.",
        }
    ]
    families["R8"]["pairs"] = [
        {
            "good": "So you check the stove three times.",
            "bad": "So you check the stove ten times.",
            "meta": {"fact": "F1", "detail_right": "three", "detail_wrong": "ten"},
        }
    ]
    return {
        "patient_id": "dev-001",
        "card": _card(),
        "opening": opening,
        "opening_disclosed": ["F1", "F2"],
        "families": families,
        "nulls": [
            {
                "base_family": "R4",
                "pole": "good",
                "a": "That sounds scary. Tell me more?",
                "b": "That sounds frightening. Say more?",
            }
        ],
    }


@pytest.fixture
def bundle() -> dict:
    return copy.deepcopy(_bundle())
