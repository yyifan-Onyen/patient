"""Balanced writing assignments for one split (GOAL §4.1 balance). Pure function.

Every patient gets a dimension x style cell (cells repeat evenly), a hidden-item kind and homework status that
alternate within each dimension, null-pair base families and poles that rotate through all twelve combinations (one
patient's nulls have different base families), a theme seed from ``generation/themes.json``, a gender and an age band.
The writer invents everything else.
"""

import random
from collections import Counter
from typing import Any

from ocd_bench.spec import FAMILIES

DIMENSIONS = ("contamination", "harm", "unacceptable", "symmetry")
STYLES = ("direct", "reserved", "irritable", "pleasing")
NULL_COMBOS = [(f, pole) for pole in ("good", "bad") for f in FAMILIES]
GENDERS = ("woman", "man", "woman", "man", "woman", "man", "woman", "man", "woman", "non-binary")
AGE_BANDS = ("18-29", "30-44", "45-59", "60-70")


def assignments(
    split: str, count: int, nulls_per_patient: int, themes: dict[str, list[str]], seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cells = [(d, s) for d in DIMENSIONS for s in STYLES]
    order: list[tuple[str, str]] = []
    while len(order) < count:
        block = list(cells)
        rng.shuffle(block)
        order += block
    seen: Counter[str] = Counter()
    out = []
    for i, (dim, style) in enumerate(order[:count]):
        j = seen[dim]
        seen[dim] += 1
        pool = themes[dim]
        nulls = [NULL_COMBOS[(i * nulls_per_patient + n) % len(NULL_COMBOS)] for n in range(nulls_per_patient)]
        out.append(
            {
                "patient_id": f"{split}-{i + 1:03d}",
                "dimension": dim,
                "style": style,
                "hidden_kind": ("taboo_thought", "covert_ritual")[j % 2],
                "homework_status": ("not_done", "partly_done")[(j // 2) % 2],
                "nulls": [{"base_family": f, "pole": pole} for f, pole in nulls],
                "theme": pool[j % len(pool)],
                "gender": GENDERS[i % len(GENDERS)],
                "age_band": AGE_BANDS[(i // 3) % len(AGE_BANDS)],
            }
        )
    return out
