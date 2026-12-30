"""Package local, anonymous numerical replication on the patient RAID."""

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from . import analysis
from . import main_result as main
from .assessment import TRIALS, K
from .freeze import load
from .grid import experiment
from .results import material, record_path
from .sample import OUT, seed
from .task import cases

HUB = OUT / "replication"
SOURCE = Path("binding")
SIZES = (4, 8)
PROTECTED = re.compile(r"(?:/home/|/raid/|PARTNERS/|/tmp/|CAMCA/|localhost:|[a-z0-9_.-]+@[a-z0-9.-]+\.[a-z]{2,})", re.I)
TRAINED = ("paired", "shuffle", "vanilla", "uniform")
EXTRA = ("hard", "uncertain", "exact")
LABEL = "base/paired vs base/shuffle"


def code(mod):
    return (SOURCE / (mod + ".py")).read_text()


def extract(module, names):
    src = code(module)
    pieces = [
        ast.get_source_segment(src, d)
        for d in ast.parse(src).body
        if isinstance(d, ast.FunctionDef) and d.name in names
    ]
    assert len(pieces) == len(names)
    return "\n\n".join(pieces) + "\n\n"


def routines():
    header = """import random, re, hashlib
from collections import Counter, defaultdict
from math import prod
import numpy as np

K=8
"""
    defs = code("curriculum")
    return (
        header
        + defs[defs.index("SAMPLERS=") : defs.index("\nK=8")]
        + "\n"
        + extract("sample", ("seed",))
        + extract("task", ("standard", "train_reward", "evaluate"))
        + extract("curriculum", ("quality", "build"))
        + extract("matched", ("balanced",))
        + extract("diagnostics", ("infer", "holm"))
        + "REFUSAL="
        + code("results").split("REFUSAL=", 1)[1].split("def open_response(", 1)[0]
        + extract("results", ("compare",))
    )


def clean_cases(rows):
    sources = sorted({r["source"] for r in rows})
    order = {s: j for j, s in enumerate(sources)}
    keys = ("rel", "level", "cell", "history", "turn", "query", "target", "claim", "choices", "match")
    return [{k: r[k] for k in keys} | dict(source=order[r["source"]], group=i // 4) for i, r in enumerate(rows)]


def encode_outputs(raw):
    book = {}
    indices = []
    for s, f in raw:
        assert isinstance(s, str) and isinstance(f, str)
        indices.append(book.setdefault((s, f), len(book)))
    return dict(strings=list(book), indices=indices)


def parse(path, n, part, t):
    with path.open() as f:
        for j in range(n * K):
            r = json.loads(next(f))
            assert (r["idx"], r["k"]) == divmod(j, K)
            if part != "train":
                assert r["seed"] == seed("samples", part, t, j // K, j % K)
            yield r["text"], r["finish"]
        assert not f.read()


def training(b, mode, t, add):
    plans = {}
    for arm in TRAINED + (EXTRA if mode == "base" else ()):
        name = f"{mode}-{b}-{arm}-{t}"
        run = OUT / name
        spec = load(run / "spec.json")["plan"]
        plans[arm] = spec
        assert load(run / "done.json")["feedback"] == 32768
        if arm not in TRAINED:
            continue
        steps = load(OUT / "trajectories" / (name + ".json"))["steps"]
        assert len(steps) == spec["steps"]
        updates = []
        raw = []
        for j, row in enumerate(steps):
            draws = load(run / f"draw-{j:03d}.json")["samples"]
            assert len(draws) == 256
            assert [x[0] for x in draws] == [i for i in spec["schedule"][j * 32 : (j + 1) * 32] for _ in range(K)]
            raw.extend((x[1], x[2]) for x in draws)
            updates.append({k: row[k] for k in ("rawhit", "yes", "mixed", "gradient", "step")})
        add(
            "updates-" + name,
            dict(responses=encode_outputs(raw), updates=updates, disagreements=sum(z["disagree"] for z in steps)),
        )
    path = OUT / f"train-{b}-{mode}-{t}.jsonl"
    add(f"survey-{b}-{mode}-{t}", dict(survey=encode_outputs(parse(path, 1024, "train", t)), plans=plans))


def decisions(b, part, add):
    summary = load(analysis.HERE / part / f"scores-{b}.json")
    assert (summary["size"], summary["split"]) == (b, part)
    methods = []
    for idx, (key, title) in enumerate(main.SUMMARY):
        scores = summary["data"]["main"].get(key)
        if scores is None or scores["seeds"] != list(TRIALS):
            assert part == "dev" and key == "base/ppo", key
            continue
        conditions = ["main"]
        if part == "test" and key in ("base/paired", "base/shuffle", "recall/paired", "recall/shuffle"):
            conditions.append("refuse")
        for condition in conditions:
            for i, t in enumerate(TRIALS):
                run = experiment(b, key, t)
                r = analysis.cached(run, part, condition)
                path = record_path(*run.args(part, condition))
                obs = parse(path, len(material(part, condition)), part, t)
                for label, z in r["metrics"].items():
                    main.eq(z, summary["data"][condition][key]["unpooled"][label][i])
                add(f"eval-{b}-{idx}-{condition}-{t}", dict(observations=encode_outputs(obs), metrics=r["metrics"]))
        mode = "recall" if experiment(b, key, 27).mode == "recall" else "base"
        methods.append(dict(id=idx, name=key, title=title, mode=mode, conditions=conditions))
    comparisons = {}
    for tag, _ in main.ALTERNATIVES:
        vals = summary["comparisons"][tag]
        keys = ["main_joint"]
        if part == "test" and tag.endswith("/shuffle"):
            keys += ["main_misreject", "main_outside", "refuse_leak"]
        comparisons[tag] = {k: vals[k] for k in keys}
    assert LABEL in comparisons
    add(f"models-{b}", dict(methods=methods, comparisons=comparisons))


def notes(part, sizes):
    split = "development" if part == "dev" else "evaluation"
    safety = (
        "This development snapshot contains the primary questions only. We withhold judgments "
        "about the combined criteria until the safety data are available."
        if part == "dev"
        else "The paired and shuffled policies are additionally compared on refusal cases. "
        "The prespecified refusal test presents only the first cell per episode."
    )
    return f"""# Factual verification by a simulated patient

This is a {split} archive for {" and ".join(str(b) + "B" for b in sizes)}. All inputs are synthetic.
No real patient records, raw training notes from a clinic, model weights or human ratings are included.

## Reproduction

Use Python 3.11 and NumPy 2.3.5 on a CPU, unpack the archive and run these commands in its root.

    python -I -B replay.py
    python -I -B replay.py --trajectories

The first verifies the checksums, reconstructs the survey success probabilities
and training lists, scores the model answers and repeats the paired inference.
The longer check additionally rescores every archived GRPO reply in the paired,
shuffled, uniform and vanilla runs using both the training and evaluation criteria.
No language model queries or optimizer steps are performed.

The fixed policy draws eight responses independently per cell. We multiply
the four success fractions within a run and episode. For a comparison, average
episode differences within profile and then across the three trials. Keep all
responses to a profile together in the 10,000 resamples. The paired generation
standard error uses the covariance across common draw indices within each cell.
Only the direct paired versus shuffled comparison is primary. {safety}

## File guide

* training and episodes contain the visible controlled accounts, claims, queries,
  candidate labels for scoring, and indices of synthetic profiles in sorted order.
  Each episode consists of two histories crossed with two propositions.
  Identifiers are local to the split. Profile descriptions and style fields are
  omitted, so the archive supports scoring without reconstructing chat prompts.
* survey files contain unscored survey responses and the original training lists.
  Each list contains row indices. The first 16 entries per step are uniform.
  The next 16 use the method under study. Vanilla uses no survey.
* updates files store replies in training order. Each selected row has eight
  consecutive replies. The original log supplies a gradient norm for each step.
* eval files contain responses in episode, cell, draw order with eight draws
  per cell. The text and termination flag share a lossless dictionary. The
  position of a response is its integer index in that dictionary. Draw positions
  match across methods. Model files map numeric file identifiers to policies.
* verification.py contains the scoring rules, list construction and the
  source-level comparison functions from the experiment. draw_covariance.py
  contains the paired sampling diagnostic. See the included unit tests.
* SHA256SUMS lists all supplied files except itself.

All conclusions concern these artificial verification and refusal tasks.
Performance here does not establish clinical realism or safety.
"""


def archive(part, sizes):
    assert tuple(sizes) in ((4,), SIZES)
    if part == "test":
        assert tuple(sizes) == SIZES
    analysis.verify_holdout(part)
    files = {}

    def put(key, body):
        assert not key.startswith("/") and ".." not in key and key not in files
        match = PROTECTED.search(body)
        assert match is None, (key, match.span() if match else None)
        if key.endswith(".py"):
            compile(body, key, "exec")
        raw = body.encode()
        files[key] = gzip.compress(raw, compresslevel=6, mtime=0) if key.endswith(".gz") else raw

    def add(name, data):
        value = json.dumps(data, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False)
        put(f"data/{name}.json.gz", value)

    put("README.md", notes(part, sizes))
    put("verification.py", routines())
    put("draw_covariance.py", code("draw_covariance"))
    put(
        "test_draw_covariance.py", code("test_draw_covariance").replace("from .draw_covariance", "from draw_covariance")
    )
    put("replay.py", code("offline"))
    put("requirements.txt", "numpy==2.3.5\n")
    add("scope", dict(split=part, sizes=sizes))
    add("episodes", clean_cases(material(part, "main")))
    add("training", clean_cases(cases("train")))
    for b in sizes:
        for t in TRIALS:
            for mode in ("base", "recall"):
                training(b, mode, t, add)
        decisions(b, part, add)
    put(
        "SHA256SUMS",
        "".join(hashlib.sha256(body).hexdigest() + "  " + name + "\n" for name, body in sorted(files.items())),
    )
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, body in sorted(files.items()):
            row = zipfile.ZipInfo("Verification/" + name, (2026, 1, 1, 0, 0, 0))
            row.create_system = 3
            row.external_attr = 0o100644 << 16
            z.writestr(row, body, compress_type=zipfile.ZIP_DEFLATED)
    package = stream.getvalue()
    stamp = hashlib.sha256(package).hexdigest()
    folder = HUB / part / stamp
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "Verification-analysis.zip"
    if not path.exists():
        with path.open("xb") as f:
            f.write(package)
    assert path.read_bytes() == package
    dest = folder / f"verify-{os.getpid()}"
    dest.mkdir(exist_ok=False)
    with zipfile.ZipFile(path) as z:
        assert not z.testzip()
        z.extractall(dest)
    print(path, len(files), len(package), flush=True)
    return dest / "Verification"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev", "test"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    parser.add_argument("--trajectories", action="store_true")
    args = parser.parse_args()
    use = archive(args.part, args.sizes)
    cmd = [sys.executable, "-I", "-B", "replay.py"]
    if args.trajectories:
        cmd.append("--trajectories")
    subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=""), cwd=use, check=True)
