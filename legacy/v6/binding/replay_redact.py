"""Make a deterministic local review copy preserving all measured labels.

The only authorized change is removal of one generated street-like span
from a rejected survey answer. Stop on any other warning. Keep the input
archive intact and test the derived one with the independent replay.
"""

import argparse
import gzip
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from .archive_test import digest
from .archive_test import run as offline
from .curriculum import quality
from .freeze import commit
from .sample import OUT
from .task import evaluate
from .warning_audit import SEARCH, outputs


def check(part, stamp, before):
    result = outputs(part, stamp)
    for k, rec in result.items():
        scan = rec["counts"]
        expected = int(before and k == part + "-survey")
        assert rec["sha"] == stamp
        assert scan["flagged"] == expected == scan["street"], (k, scan)
    return result


def make(part, stamp):
    assert __debug__ and re.fullmatch("[0-9a-f]{64}", stamp)
    root = OUT / "replication" / part
    src = root / stamp / "Verification-analysis.zip"
    assert digest(src.read_bytes()) == stamp
    stats = check(part, stamp, True)
    docs = {}
    with zipfile.ZipFile(src) as z:
        assert z.testzip() is None
        for member in z.namelist():
            assert re.fullmatch(r"Verification/[A-Za-z0-9_./-]+", member) and ".." not in member
            name = member[len("Verification/") :]
            assert name not in docs
            docs[name] = z.read(member)

    def manifest():
        return "".join(digest(v) + "  " + k + "\n" for k, v in sorted(docs.items()) if k != "SHA256SUMS").encode()

    assert docs["SHA256SUMS"] == manifest()
    key = "data/survey-4-base-27.json.gz"
    row = json.loads(gzip.decompress(docs[key]))
    cases = json.loads(gzip.decompress(docs["data/training.json.gz"]))
    lut = row["survey"]["strings"]
    schedule = row["survey"]["indices"]
    hits = [k for k, (s, _) in enumerate(lut) if SEARCH["street"](s)]
    assert len(hits) == 1
    (j,) = hits
    assert Counter(schedule)[j] == 1 and schedule.index(j) // 8 == 622
    r = cases[622]
    text, stop = lut[j]
    match = SEARCH["street"](text)
    replacement = text[: match.start()] + "[address withheld]" + text[match.end() :]
    assert stop == "stop" and not any(f(replacement) for f in SEARCH.values())
    assert quality(r, text, "base") == quality(r, replacement, "base") == 0
    assert evaluate(text, r) == evaluate(replacement, r)
    lut[j][0] = replacement
    assert len(set(map(tuple, lut))) == len(lut)
    docs[key] = gzip.compress(
        json.dumps(row, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(),
        compresslevel=6,
        mtime=0,
    )
    docs["README.md"] += b"""
## Editing of a synthetic survey reply

This local review copy withholds one address-like span invented by the
4B direct model during the initial survey (run 27). Its response was
invalid. Replacing the span with [address withheld] leaves the survey
grade and every field of the evaluation rule unchanged. No task inputs,
output indices, decisions, update logs or analysis code were changed.
The copy is intended for evaluating the analysis. This screen only tests
a small list of patterns and provides no guarantee of anonymity.
"""
    docs["SHA256SUMS"] = manifest()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as output:
        for k, v in sorted(docs.items()):
            info = zipfile.ZipInfo("Verification/" + k, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, v, compress_type=zipfile.ZIP_DEFLATED)
    package = buf.getvalue()
    target = digest(package)
    assert target != stamp
    folder = root / target
    folder.mkdir(exist_ok=True)
    dest = folder / src.name
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(package)
    assert dest.read_bytes() == package
    after = check(part, target, False)
    assert all(stats[k]["counts"]["n"] == after[k]["counts"]["n"] for k in stats)
    assert digest(src.read_bytes()) == stamp
    print("Review copy", target, flush=True)
    offline(part, target)
    commit(
        folder / "editing.json",
        dict(
            input=stamp,
            review=target,
            part=part,
            change="one rejected survey span",
            before=stats,
            after=after,
            program=digest(Path(__file__).read_bytes()),
        ),
    )
    print("Checked", target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("stamp")
    args = p.parse_args()
    make(args.part, args.stamp)
