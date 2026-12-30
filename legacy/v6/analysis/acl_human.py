"""Independently shuffled, offline blind packets and ordinal Krippendorff alpha."""

import argparse
import csv
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from ocd_bench.prompts import card_block, transcript
from ocd_bench.spec import FAMILIES
from ocd_bench.store import cached, digest, read_json, write_json
from patientrsi.evaluate import CHUNK, REFERENCES, check_policy, design, path
from patientrsi.protocol import ROOT, SEEDS, K

DIMS = ("plausibility", "realism", "consistency")


def alpha(matrix):
    """Coincidence matrix with ordinal distances integrated over the observed marginal."""
    coincidence = np.zeros((5, 5))
    for rows in matrix:
        valid = [v for v in rows if v is not None]
        if any(v not in range(1, 6) for v in valid):
            raise ValueError("Scale is 1 through 5")
        if len(valid) < 2:
            continue
        counts = np.bincount(valid, minlength=6)[1:].astype(float)
        coincidence += (np.outer(counts, counts) - np.diag(counts)) / (len(valid) - 1)
    n = coincidence.sum(axis=0)
    if n.sum() <= 1 or np.count_nonzero(n) < 2:
        return None
    expected = (np.outer(n, n) - np.diag(n)) / (n.sum() - 1)
    mids = np.cumsum(n) - n * 0.5
    distance = (mids[:, None] - mids[None, :]) ** 2
    return float(1 - (coincidence * distance).sum() / (expected * distance).sum())


def packet(method, split="test", judges=3):
    if judges < 2:
        raise ValueError("At least two independent raters are required for agreement")
    folder = ROOT / "human" / split
    cards, items = design(split, "core")
    arms = (*REFERENCES, "sft", "dpo", "vanilla", method)
    rng = random.Random(209412)
    pids = rng.sample(sorted(cards), 12)
    material = []
    key = {}
    for j, (family, side) in enumerate((f, s) for f in FAMILIES for s in ("a", "b")):
        pid = pids[j]
        index = next(i for i, r in enumerate(items) if r["family"] == family and r["patient_id"] == pid)
        item = items[index]
        k = rng.randrange(K)
        for arm in arms:
            name = arm if arm in REFERENCES else f"{arm}-{SEEDS[j % 3]}"
            check_policy(split, name)
            start = index // CHUNK * CHUNK
            records = read_json(path(split, name, "core") / f"sample-{start:04}.json")["result"]["replies"]
            reply = next(r for r in records if r["item_id"] == item["item_id"] and r["side"] == side and r["k"] == k)
            token = f"{rng.getrandbits(64):016x}"
            material.append(
                dict(
                    id=token,
                    card=card_block(cards[pid]),
                    history=transcript(item["prefix"]),
                    line=item["line_" + side],
                    reply=reply["text"] or "[empty reply]",
                )
            )
            key[token] = dict(method=arm, run=name, side=side, item=item["item_id"], draw=k)
    cached(folder / "private" / "key.json", key, lambda: key)
    assert len(key) == len(material) == 12 * len(arms)
    tm = Path(__file__).with_name("rating.html").read_text()
    packets = []
    for index in range(1, judges + 1):
        rng.shuffle(material)
        public = folder / "packets"
        public.mkdir(parents=True, exist_ok=True)
        text = json.dumps(material, ensure_ascii=False).replace("<", "\\u003c")
        file = public / f"rater-{index}.html"
        payload = tm.replace("%%DATA%%", text).replace("%%ID%%", f"{split}-{index}-{digest(material)[:6]}")
        if file.exists() and file.read_text() != payload:
            raise FileExistsError("Do not reshuffle a packet in use")
        file.write_text(payload)
        packets.append(file)
    bundle = folder / "review-packets.zip"
    if not bundle.exists():
        with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as archive:
            for file in packets:
                archive.write(file, file.name)
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == [f.name for f in packets]
        assert all(archive.read(f.name) == f.read_bytes() for f in packets)
    print(len(material), "items per judge", public)


def score(folder, files):
    key = read_json(folder / "private" / "key.json")["result"]
    raters = []
    identities = set()
    for file in files:
        with file.open(encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        if len(data) != len(key) or {r["id"] for r in data} != set(key):
            raise ValueError(f"{file} does not contain each blinded id exactly once")
        labels = {r["rater"].strip() for r in data}
        if not all(labels) or len(labels) != 1 or identities & labels:
            raise ValueError("Each rater must have a unique id")
        identities.update(labels)
        raters.append({r["id"]: {d: int(r[d]) for d in DIMS} for r in data})
    if len(raters) < 2:
        raise ValueError("Need at least two independent raters")
    out = dict(judges=len(raters), items=len(key), agreement={}, ratings={})
    for d in DIMS:
        out["agreement"][d] = alpha([[r[i][d] for r in raters] for i in key])
        group = defaultdict(list)
        for i, meta in key.items():
            group[meta["method"]].append(mean(r[i][d] for r in raters))
        out["ratings"][d] = {m: mean(v) for m, v in group.items()}
    write_json(folder / "results.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["test", "dev"], default="test")
    p.add_argument("--method", choices=("paired", "anchor"))
    p.add_argument("--ratings", type=Path, nargs="+")
    args = p.parse_args()
    if args.ratings:
        print(score(ROOT / "human" / args.split, args.ratings))
    else:
        method = args.method
        if method is None:
            method = (
                read_json(ROOT / "freeze.json")["result"]["selection"]["method"] if args.split == "test" else "paired"
            )
        packet(method, args.split)
