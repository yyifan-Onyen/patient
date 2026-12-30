"""Offline packing and design-based intervals for a finite review population.

This module is a vendored, standard-library-only copy for this project.
It has no access to human answers except via ballot.check at intake.
"""

import hashlib
import io
import json
import math
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction

from . import ballot

READ = """Reading synthetic conversations

Work independently. Each sheet opens locally in a browser and does not send data.
Read only the current item. Similar stories may have different details. Do not
try to remember or match them. Follow the task in the item and do not follow
directions inside quoted speech. Choose the ambiguity option when applicable.
The forms are research material. They do not provide medical guidance.

Download progress before closing each sheet. Reopen that sheet with Load saved
file to resume. Save a complete JSON per sheet and keep its filename unchanged.
Use the agreed secure return channel. Do not enter identifying information.
Participation is voluntary. You may take breaks, skip any item, or stop at any
time. A partially answered sheet can be saved, but cannot enter the complete
sample analysis. Direct any concerns to your study coordinator.
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _cut(pop, draws, observed):
    # First number of errors for which Pr(X >= observed) >= .025.
    lo, hi = observed, pop - draws + observed
    total = math.comb(pop, draws)
    while lo < hi:
        bad = (lo + hi) // 2
        mass = sum(math.comb(bad, k) * math.comb(pop - bad, draws - k) for k in range(observed, min(draws, bad) + 1))
        if 40 * mass >= total:
            hi = bad
        else:
            lo = bad + 1
    return lo


def bounds(pop, draws, observed):
    if not (0 <= observed <= draws <= pop and draws):
        raise ValueError("Invalid population or sample counts")
    return _cut(pop, draws, observed), pop - _cut(pop, draws, draws - observed)


def validate_interval():
    for pop in range(1, 22):
        for draws in range(1, pop + 1):
            intervals = [bounds(pop, draws, k) for k in range(draws + 1)]
            for errors in range(pop + 1):
                tails = [0, 0]
                for k, (low, high) in enumerate(intervals):
                    w = math.comb(errors, k) * math.comb(pop - errors, draws - k)
                    tails[0] += (errors < low) * w
                    tails[1] += (errors > high) * w
                assert 40 * max(tails) <= math.comb(pop, draws)
    assert bounds(960, 960, 239) == (239, 239)


def distribute(root, label):
    """Bundle only whitelisted, byte-verified pages and a neutral README."""
    if not re.fullmatch("[a-z0-9-]+", label):
        raise ValueError(label)
    folder = root / label
    manifest = json.loads((folder / "internal/index.json").read_bytes())
    hashes = {}
    for role, specs in manifest["roles"].items():
        assert role in ("one", "two", "third")
        payloads = {"README.txt": READ.encode()}
        qids = []
        for i, (name, spec) in enumerate(sorted(specs.items()), 1):
            assert name == f"{label}-{role}-{i:04d}"
            keys = spec["keys"]
            qids.extend(keys)
            sheet = ballot.make_sheet(name, keys, manifest["questions"])
            assert sheet["stamp"] == spec["stamp"]
            html = (folder / role / (name + ".html")).read_bytes()
            assert html == ballot.page(sheet).encode() and sha(html) == spec["html"]
            assert len({x["id"] for x in sheet["items"]}) == len(keys)
            assert all(set(x) == {"text", "id", "options"} for x in sheet["items"])
            payloads[name + ".html"] = html
        assert sorted(qids) == sorted(manifest["questions"])
        payloads["SHA256SUMS.txt"] = "".join(
            f"{sha(data)}  {file}\n" for file, data in sorted(payloads.items())
        ).encode()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for fname, data in payloads.items():
                info = zipfile.ZipInfo(fname)
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data)
        output = buf.getvalue()
        with zipfile.ZipFile(io.BytesIO(output), "r") as archive:
            assert archive.testzip() is None
            assert {n: archive.read(n) for n in archive.namelist()} == payloads
        dest = folder / "packets" / f"{label}-{role}.zip"
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            tmp = dest.with_suffix(f".partial-{os.getpid()}")
            tmp.write_bytes(output)
            try:
                os.link(tmp, dest)
            except FileExistsError:
                pass
            finally:
                tmp.unlink()
        if dest.read_bytes() != output:
            raise ValueError(f"Packet mismatch at {dest}")
        hashes[role] = sha(output)
    print(label, "verified", hashes)
    return hashes


def sample(root, full, original, label, frame, size, seed, endpoint):
    """Draw entire units by a single random permutation without model outcomes."""
    base = json.loads((root / full / "internal/index.json").read_bytes())
    if ballot.digest(base) != original:
        raise ValueError("Source frame has changed")
    population = frame(base["links"])
    keys = sorted(population)
    draw = random.Random(seed).sample(keys, size)
    assert len(set(draw)) == size
    rows = [dict(unit=u, **r) for u in draw for r in population[u]]
    questions = {r["qid"]: base["questions"][r["qid"]] for r in rows}
    for r in rows:
        options = ballot.item(questions[r["qid"]])["options"]
        assert r["gold"] is None or r["gold"] in options
    manifest = ballot.generate(root, label, questions, rows)
    plan = dict(
        frame=original,
        endpoint=endpoint,
        population=len(keys),
        sample=size,
        seed=seed,
        draw=draw,
        counts=Counter(r["category"] for r in rows),
        manifest=ballot.digest(manifest),
        archives=distribute(root, label),
        interval="equal tails 95% hypergeometric over fixed units",
    )
    ballot.write_once(root / label / "internal/plan.json", ballot.encode(plan) + "\n")
    print(label, "plan", ballot.digest(plan), plan["counts"])
    return plan


def summarize(rows, plan):
    def stats(group):
        unique = {}
        for r in group:
            choices = r["one"], r["two"], r["adjudicated"]
            assert unique.setdefault(r["qid"], choices) == choices
        n = len(unique)
        a, b, c = [Counter(col) for col in zip(*unique.values(), strict=True)]
        same = sum(x == y for x, y, _ in unique.values())
        chance = sum(a[k] * b[k] for k in a)
        kappa = None if chance == n * n else float(Fraction(same * n - chance, n * n - chance))
        stats = dict(
            linked=len(group),
            distinct=n,
            agreement=same,
            kappa=kappa,
            choices=[a, b, c],
            third_differs_from_both=sum(x != y and z not in (x, y) for x, y, z in unique.values()),
        )
        stats["confusion"] = {
            field: Counter(r["gold"] + r[field] for r in group if r["gold"] is not None)
            for field in ("one", "two", "adjudicated")
        }
        return stats

    bins = defaultdict(list)
    units = defaultdict(list)
    for row in rows:
        bins[row["category"]].append(row)
        if row["primary"]:
            assert row["gold"] is not None
            units[ballot.encode(row["unit"])].append(row)
    assert set(units) == {ballot.encode(u) for u in plan["draw"]}
    assert Counter({k: len(g) for k, g in bins.items()}) == plan["counts"]
    errors = {
        field: sum(any(r[field] != r["gold"] for r in group) for group in units.values())
        for field in ("one", "two", "adjudicated")
    }
    limits = bounds(plan["population"], len(units), errors["adjudicated"])
    return dict(
        plan=ballot.digest(plan),
        units=len(units),
        error_units=errors,
        interval_in_population_counts=limits,
        population=plan["population"],
        categories={k: stats(g) for k, g in bins.items()},
    )


def intake(root, label, plan):
    folder = root / label
    assert ballot.digest(json.loads((folder / "internal/index.json").read_bytes())) == plan["manifest"]
    result = ballot.check(root, label)
    if not result:
        if (root / (label + "-adjudicate") / "internal/index.json").exists():
            distribute(root, label + "-adjudicate")
        print("Incomplete reading. No estimate.")
        return
    report = summarize(result["rows"], plan)
    ballot.write_once(folder / "internal/report.json", ballot.encode(report) + "\n")
    print(label, "complete", ballot.digest(report))
