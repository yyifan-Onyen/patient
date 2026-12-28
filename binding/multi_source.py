"""Read the public Multi-Source Memory Benchmark through its pinned atom interface.

Only arrays of answer indices leave the predictor boundary. Filenames and
split metadata are used here to join artifacts. No methods parse an ID.
Data CC BY 4.0, package Apache-2.0, Yang, Schonlau & Sucholutsky 2026.
See docs/experiment/binding/multisource.md for provenance and file hashes.
"""

import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .freeze import hashof
from .sample import OUT, ROOT

RUN = OUT / "multi-source"
SEEDS = tuple(f"s202603{i}" for i in range(21, 25))
SPLITS = dict(train=216, dev=48, calibration=96, test=120)
BASE = ROOT / "downloads" / "multisource"
VERSION = "7a44de847315c244d675646b6e92910474493526"
CODE = BASE / ("multisource-membench-" + VERSION)
PAPER = BASE / "code.zip"
ARCHIVE = BASE / "multisource-memory-benchmark-data-v0.1.0.zip"
OFFICIAL = "0b40c7d93795db3445235b294a47f7e02ec70f8a4a0b7973cb91cb6dcffbcece"
DATA = "7b0f9df70e7b743d191fc55a73e7ea0530f5b56e122ae5ba4a0740e6eded41d3"


def verify_files():
    for path, value in ((PAPER, OFFICIAL), (ARCHIVE, DATA)):
        assert path.resolve().is_relative_to(ROOT.resolve()) and path.is_file()
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == value
    with zipfile.ZipFile(PAPER) as z:
        recorded = set()
        for file in z.namelist():
            if file.endswith((".py", ".yaml", ".yml")):
                path = BASE / file
                assert path.resolve().is_relative_to(CODE) and (path.read_bytes() == z.read(file))
                recorded.add(path)
        assert not (set((CODE / "src").rglob("*.py")) - recorded)
    assert CODE.resolve() == CODE and not (CODE / "src" / "survey2agent").is_symlink()


verify_files()
sys.path.insert(0, str(CODE / "src"))
os.environ["S2A_DATA_ROOT"] = str(BASE / "data")
from survey2agent import extraction as sx  # noqa: E402
from survey2agent.data_generation.split_assigner import assign_splits  # noqa: E402
from survey2agent.extraction._mu_shell import compute_all_mu  # noqa: E402

assert Path(sx.__file__).resolve().is_relative_to(CODE)
QUESTIONS = tuple(sx.QUESTIONS)
SOURCES = tuple(sx.SOURCE_NAMES)
SPACES = tuple(tuple(sx.QUESTIONS[q]["answer_space"]) for q in QUESTIONS)
WIDTHS = tuple(map(len, SPACES))
NQ = len(QUESTIONS)
NS = len(SOURCES)
assert (NQ, NS) == (18, 5)
MISSING = -1
OTHER = -2


class Bundle:
    def __init__(self):
        self.zip = zipfile.ZipFile(ARCHIVE)
        self.paths = {p.replace(chr(92), "/"): p for p in self.zip.namelist()}
        assert len(self.paths) == len(self.zip.namelist()) == 29131
        self.map = None
        self.training_metadata = {}
        for s in SEEDS:
            directory = f"benchmark/seeds/{s}/config/"
            assignment = self.read(directory + "persona_splits.json")["mapping"]
            people = self.read(directory + "personas.json")["personas"]
            assert assign_splits(people)["mapping"] == assignment
            assert Counter(assignment.values()) == SPLITS and len(assignment) == 480
            if self.map is None:
                self.map = assignment
            assert self.map == assignment
            self.training_metadata[s] = {
                r["id"]: r["difficulty_type"] for r in people if assignment[r["id"]] in ("train", "calibration")
            }
        self.ids = {k: tuple(sorted(p for p, v in self.map.items() if v == k)) for k in SPLITS}
        # The sampled persona can repeat across seeds. All versions stay
        # in the same split. Include that unit in uncertainty calculations.
        for seed in SEEDS:
            available = [Path(p).stem for p in self.paths if p.startswith(f"extracted_atoms/{seed}/")]
            assert tuple(sorted(available)) == self.ids["test"]

    def read(self, key):
        return json.loads(self.zip.read(self.paths[key]))

    def direct(self, seed, ref):
        path = f"benchmark/seeds/{seed}/{ref}/structural_sources/"
        raw = {s: self.read(path + s + ".json") for s in SOURCES}
        # Same input contract as the reference's load_sources, with no I/O
        # beyond the five structured sources. No event or derivation tables.
        source = {s: (v if s == "profile_ltm" else v.get("records", [])) for s, v in raw.items()}
        return compute_all_mu(source)

    def atom(self, seed, ref, mode):
        if mode == "direct":
            return self.direct(seed, ref)
        assert mode == "extracted" and self.map[ref] == "test"
        doc = self.read(f"extracted_atoms/{seed}/{ref}.json")
        a = sx.ExtractedAtom.from_json(doc)
        assert a.persona == ref
        return a.extraction

    def label(self, seed, ref):
        answers = self.read(f"benchmark/seeds/{seed}/{ref}/ground_truth.json")
        assert set(answers) == set(QUESTIONS)
        return tuple(SPACES[i].index(answers[q]["answer"]) for i, q in enumerate(QUESTIONS))


@lru_cache(None)
def resources():
    return Bundle()


def index(grid):
    """The predictor's representation. Distinguish missing from out of vocabulary."""

    def symbol(v, j):
        if v is None:
            return MISSING
        if v not in SPACES[j]:
            return OTHER
        return SPACES[j].index(v)

    return [[symbol(grid[q][s], j) for s in SOURCES] for j, q in enumerate(QUESTIONS)]


def encode(nodes):
    x = np.array([index(a) for a in nodes], dtype=np.int16)
    assert x.shape == (len(nodes), NQ, NS)
    x.setflags(write=False)
    return x


def answer_dict(row):
    return {q: SPACES[j][v] for j, (q, v) in enumerate(zip(QUESTIONS, row, strict=True))}


def evaluate(x, y):
    assert x.shape == y.shape and x.shape[-1] == NQ
    return (x == y).mean().item()


@lru_cache(None)
def public(seed, split):
    """Train and validation records. No held-out results are used for development."""
    b = resources()
    assert seed in SEEDS and split in ("train", "dev", "calibration")
    ids = b.ids[split]
    nodes = [b.direct(seed, p) for p in ids]
    x = encode(nodes)
    y = np.array([b.label(seed, p) for p in ids], dtype=np.int16)
    assert len(x) == len(y) == SPLITS[split] and y.shape == (len(x), NQ)
    y.setflags(write=False)
    return x, y


def manifest():
    rows = {}
    for seed in SEEDS:
        rows[seed] = {}
        for split in ("train", "dev"):
            x, y = public(seed, split)
            rows[seed][split] = hashof([x.tolist(), y.tolist()])
            print(
                seed,
                split,
                x.shape,
                "missing",
                int((x == MISSING).sum()),
                "invalid",
                int((x == OTHER).sum()),
                rows[seed][split][:16],
                flush=True,
            )
    return dict(
        version=VERSION,
        data=DATA,
        code=OFFICIAL,
        rows=rows,
        splits=hashof(resources().ids),
        questions=hashof(sx.QUESTIONS),
    )


if __name__ == "__main__":
    print(hashof(manifest()), flush=True)
