"""Anonymous score archive for two diary studies. No patient text or calls to model APIs."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import month_independent as alt
from . import multi_report as old
from . import multi_table
from .freeze import hashof, load

OUTPUT = old.d.RUN / "score-replay"
RANDOM = list(old.model.random_maps())
FIXED = {"script": "diary_recheck.py", "summary": "study.json"}
INTRO = """# Diary decision replay

The two studies here differ from the main simulated patient task. All data are synthetic. This package
checks scoring and paired uncertainty from integer predictions. It does not retrain a reader,
regenerate examples, check clinical claims or support human assessments.

## Run

Extract the package. From the folder containing replay.py, use `python -I -B replay.py` with CPython
3.11 and NumPy 2.3.5. No network, model weights or GPU is needed. The run should report 28 simultaneous
intervals in two families. They are in percentage points, with distinct critical values. SHA256SUMS
protects files against inadvertent changes. The enclosing archive has a separate checksum.

## Format

- study.json lists the first-axis labels, question order, answer space sizes, expected estimates,
source checksums and the score registry versions. Each question uses its own zero-based answer index.
Negative predictions count as wrong. There are no raw diaries, answers in words, names, absolute paths
or model prompts.
- release.npy has axes reader (including gold), release, profile and question. Only systems present in
all four releases are included. For a fixed profile index all four releases stay together when
resampling. The mean of the 32 random-date readers is computed from their individual accuracies. We
recount answer-all accuracy and the family of 18 contrasts using 20,000 draws of the 120 profile
indices. This does not replay the abstention metrics.
- paired.npy has axes reader (including gold), generation batch, profile, underlying month, rendering
and question. Each batch contains 120 new profiles. Both renderings must give the same target for each
month and targets must differ between months to enter the change endpoint. The same permutation model
answers all four variants before we score and average over its 32 possible versions. We evaluate 10
contrasts simultaneously, using 30,000 draws of whole batches within the four original fits. The last
check considers all 153 pairs of omitted questions.
- linked uses shared dates, totals uses only totals, and shuffle-101 through shuffle-132 use random
dates. The archived answers from the public study and computed-vote systems do not use the same inputs
as the diary readers. A comparison of answer-grid-direct with DSNBF-direct holds the computed votes
fixed.

## Sources and changes

Tiancheng Yang, Matthias Schonlau and Ilia Sucholutsky, [Selective QA over Conflicting Multi-Source
Personal Memory](https://arxiv.org/abs/2605.30087), 2026. We used [the public
benchmark](https://huggingface.co/datasets/ytc1997/multisource-membench) under [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/). We extracted decision indices from the released
synthetic targets and archived decisions, added new predictions, and generated separate paired months
using the upstream
[code](https://github.com/TianchengY/multisource-membench/tree/7a44de847315c244d675646b6e92910474493526).
The original distribution and implementation are not bundled. The modified arrays do not imply
endorsement by the original authors.
"""


def packed(a):
    b = io.BytesIO()
    assert np.all((a >= -2) & (a < np.array(old.d.WIDTHS)))
    assert np.array_equal(a, a.astype(np.int8))
    np.save(b, a.astype(np.int8), allow_pickle=False)
    return b.getvalue()


def release():
    doc = load(old.OUT / (multi_table.MAIN + ".json"))
    assert hashof(doc) == multi_table.MAIN
    data = old.receipts()
    y = old.targets()
    assert doc["targets"] == hashof(y.tolist())
    selected = sorted(set.intersection(*(set(v) for v in data.values())) - set(RANDOM))
    names = ["gold", *RANDOM, *selected]
    a = np.stack([y] + [np.asarray([data[s][m]["pred"] for s in old.d.SEEDS]) for m in names[1:]])
    assert a.shape == (52, 4, 120, 18)
    info = dict(
        original=multi_table.MAIN,
        plan=doc["plan"],
        systems=names,
        scores={
            m: [row["forced"] for row in v["individual"]]
            for m, v in doc["estimates"].items()
            if len(v["individual"]) == 4
        },
        comparisons=[
            dict(a=v["a"], b=v["b"], values=[v["estimate"], *v["simultaneous"]])
            for v in doc["intervals"]["comparisons"]
        ],
        cut=doc["intervals"]["cutoff"],
    )
    return info, packed(a)


def months():
    r = load(alt.ROOT / "results.json")
    meta = load(alt.ROOT / "outputs.json")
    assert hashof(r) == alt.RESULT and hashof(meta) == r["outputs"]
    names = ["gold"] + RANDOM + [m for m in alt.EXACT if m not in RANDOM]
    a = np.empty((len(names), 64, 120, 2, 2, 18), np.int8)
    assert a.shape[0] == 37
    for b in range(64):
        filename = f"{b:02}.json"
        g = load(alt.ROOT / "scored" / filename)
        rcv = load(alt.ROOT / "predictions" / filename)
        assert hashof(g) == r["scoring"][b] and hashof(rcv) == meta["receipts"][b]
        assert rcv["stamp"] == meta["plan"] and rcv["batch"] == b and g["outputs"] == hashof(meta)
        z = rcv["stored"]
        assert z["fit"] == old.d.SEEDS[b % 4]
        order = np.random.default_rng(90000 + b).permutation(480)
        assert hashof(order.tolist()) == z["order"]
        expected = (120, 2, 2, 18)
        a[0, b] = np.array(g["gold"]).reshape(expected)
        predictions = np.stack([rcv["outputs"][m]["pred"] for m in names[1:]])
        assert np.all((predictions >= -2) & (predictions < np.asarray(old.d.WIDTHS)))
        a[1:, b] = predictions[:, np.argsort(order)].reshape(36, *expected)
    keys = ("accuracy", "four")
    report = r["scores"]
    info = dict(
        original=alt.RESULT,
        outputs=hashof(meta),
        plan=meta["plan"],
        systems=names,
        scores={m: [row[k]["num"] for k in keys] for m, row in report["overall"].items()},
        comparisons=[
            dict(
                a=v["method"],
                b=v["comparison"],
                values=[v["point"], *v["interval"]],
                endpoint=keys.index(v["endpoint"]),
            )
            for v in report["comparisons"]
        ],
        cut=report["critical"],
    )
    return info, packed(a)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def digest_set(files):
    return "".join(sha(v) + "  " + k + "\n" for k, v in sorted(files.items())).encode()


def archive():
    base, a = release()
    print("Checked release", len(a), flush=True)
    more, b = months()
    print("Checked generated months", len(b), flush=True)
    doc = dict(
        questions=old.d.QUESTIONS,
        widths=old.d.WIDTHS,
        versions=old.d.SEEDS,
        data=old.d.DATA,
        code=old.d.VERSION,
        release=base,
        paired=more,
    )
    files = {
        "study.json": (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        "replay.py": Path(__file__).with_name(FIXED["script"]).read_bytes(),
        "README.md": INTRO.encode(),
        "release.npy": a,
        "paired.npy": b,
    }
    assert not any(
        s in v for v in files.values() for s in (b"/home/", b"/raid/", b"@partners.", Path.home().name.encode())
    )
    files["SHA256SUMS"] = digest_set(files)
    pack = io.BytesIO()
    with zipfile.ZipFile(pack, "w") as z:
        for k, v in sorted(files.items()):
            entry = zipfile.ZipInfo("Diary/" + k, (2026, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100600 << 16
            z.writestr(entry, v, compress_type=zipfile.ZIP_DEFLATED)
    return pack.getvalue()


def isolated(data):
    def run(root, good):
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
        r = subprocess.run(
            [sys.executable, "-I", "-B", "replay.py"], capture_output=True, cwd=root, env=env, timeout=180
        )
        assert (r.returncode == 0) == good, (r.stdout[-450:], r.stderr[-650:])
        if good:
            assert r.stdout.count(b"Checked 28 simultaneous intervals") == 1
            return r.stdout
        assert b"AssertionError" in r.stderr
        return b""

    OUTPUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="temporary-") as tmp:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert set(z.namelist()) == {
                "Diary/" + k
                for k in ("replay.py", "README.md", "study.json", "release.npy", "paired.npy", "SHA256SUMS")
            }
            assert not z.testzip()
            z.extractall(tmp)
        d = Path(tmp) / "Diary"
        stdout = run(d, True)
        p = d / "study.json"
        rec = json.loads(p.read_bytes())
        rec["paired"]["scores"]["linked"][0] += 1
        p.write_text(json.dumps(rec, sort_keys=True))
        run(d, False)
        (d / "SHA256SUMS").write_bytes(
            digest_set({f.name: f.read_bytes() for f in d.iterdir() if f.name != "SHA256SUMS"})
        )
        run(d, False)
        return stdout


def main():
    data = archive()
    out = isolated(data)
    folder = OUTPUT / sha(data)
    folder.mkdir(exist_ok=True)
    for name, payload in [("Diary-decisions.zip", data), ("reproduced.txt", out)]:
        file = folder / name
        if not file.exists():
            with file.open("xb") as f:
                f.write(payload)
        assert file.read_bytes() == payload
    print("Verified offline replay and two negative controls", sha(data), len(data))


if __name__ == "__main__":
    main()
