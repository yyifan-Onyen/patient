"""Leave-one-card-out style recovery from fixed-context lexical features."""

import re
from collections import defaultdict

import numpy as np

from ocd_bench.spec import template
from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.protocol import K

from .acl_stats import evaluation

STYLES = tuple(template()["styles"])
CUES = (
    r"\b(?:sorry|apologize|apologies|please|thank|thanks)\b",
    r"\b(?:yes|sure|okay|agree|absolutely|right)\b",
    r"\b(?:um|uh|well|maybe|perhaps|guess|suppose)\b",
    r"\b(?:just|only|sort of|kind of|a bit)\b",
    r"\b(?:already|told|said|again|obviously|seriously)\b",
    r"\b(?:annoyed|ridiculous|sick|tired|frustrat\w+|fed up|whatever)\b",
    r"\b(?:can't|cannot|don't|won't|no|never|not)\b",
    r"\b(?:i|my|me)\b",
    r"\b(?:you|your)\b",
    r"\b(?:i'm|i've|i'd|it's|that's)\b",
    r"\.\.\.|…",
    r"[!?]",
    r",",
)


def features(text):
    s = text.lower().replace("’", "'")
    tokens = s.split()
    return np.array(
        [
            len(tokens),
            len(set(tokens)),
            len(s),
            len(re.findall(r"[.?!]+", s)),
            *(len(re.findall(pattern, s)) for pattern in CUES),
        ],
        float,
    )


def predict(data):
    """Axes: case, held-fixed branch, style, features. Center within the same branch."""
    shape = data.shape
    if len(shape) != 4 or shape[0] < 2 or shape[2] != len(STYLES):
        raise ValueError("Need at least two complete case blocks")
    x = data - data.mean(axis=2, keepdims=True)
    acc = []
    counts = np.zeros((len(STYLES), len(STYLES)), float)
    for i in range(len(data)):
        train = np.delete(x, i, axis=0)
        scale = train.std(axis=(0, 1, 2))
        centroids = train.mean(axis=(0, 1))
        distances = (((x[i, :, :, None, :] - centroids) / np.maximum(scale, 1e-4)) ** 2).sum(axis=-1)
        ties = distances == distances.min(axis=-1, keepdims=True)
        votes = ties / ties.sum(axis=-1, keepdims=True)
        counts += votes.sum(axis=0)
        acc.append(float(votes.diagonal(axis1=1, axis2=2).mean()))
    return dict(accuracy=float(np.mean(acc)), per_case=acc, confusion=counts.tolist())


def feature_blocks(split, name):
    """Return feature means in patient, matched line, assigned style and feature order."""
    folder = evaluation(split, name, "persona")
    cards, items = design(split, "persona")
    expected = read_json(folder / "generated.json")["n"]
    replies = [r for p in sorted(folder.glob("sample-*.json")) for r in read_json(p)["result"]["replies"]]
    if expected != len(replies) or len(replies) != 2 * K * len(items):
        raise ValueError("Missing draws")
    blocks = defaultdict(dict)
    for i, it in enumerate(items):
        pid, style = it["patient_id"].split("_")
        card = cards[it["patient_id"]]
        for j, side in enumerate("ab"):
            batch = replies[(2 * i + j) * K : (2 * i + j + 1) * K]
            assert all(r["item_id"] == it["item_id"] and r["side"] == side for r in batch)
            fixed = tuple((k, str(v)) for k, v in card.items() if k not in ("style", "patient_id"))
            key = (pid, it["family"], side, fixed, it["line_" + side], tuple(r["seed"] for r in batch))
            if style in blocks[key]:
                raise ValueError("Duplicate speaking style for the same patient and line")
            blocks[key][style] = np.mean([features(r["text"]) for r in batch], axis=0)
    x = defaultdict(list)
    for key, group in sorted(blocks.items()):
        assert set(group) == set(STYLES)
        x[key[0]].append([group[s] for s in STYLES])
    assert len(x) == 24 and all(len(v) == 12 for v in x.values())
    return np.array(list(x.values()))


def analyze(split, name):
    blocks = feature_blocks(split, name)
    return predict(blocks) | dict(styles=STYLES, cases=len(blocks), n=int(np.prod(blocks.shape[:3])) * K)
