"""Run the frozen analysis, converting only the size keys at JSON serialization.

In analysis.family, keys are 'family' and the integers 4 and 8. json.dumps
with sort_keys=True tries to compare strings and integers in Python, before
converting them to the strings required by JSON. The per-size computations,
gates, family correction, holdout assertions and all response files are unchanged.
"""

import argparse
import json

from . import analysis as a
from . import freeze as f

META = f.HERE / "contrast-writer.json"


def register():
    result = dict(
        study=f.hashof(f.design()),
        implementation=a.identity("binding/analysis.py"),
        writer=a.identity(__file__),
        reason="convert only contrast size keys to strings before sorting",
        expected=list(a.SIZES),
    )
    if not META.exists():
        assert not (a.HERE / "test" / "contrasts.json").exists()
    f.commit(META, result)
    return f.hashof(result)


def convert(raw):
    assert tuple(a.SIZES) == (4, 8)
    result = {}
    for name, row in raw.items():
        assert set(row) == {"family", 4, 8} and row["family"] in ("primary", "secondary")
        result[name] = {"family": row["family"], "4": row[4], "8": row[8]}
    # Check against native Python JSON serialization without key sorting.
    ref = json.loads(json.dumps(raw, sort_keys=False, allow_nan=False, default=a.native))
    assert ref == result
    return result


def run(part):
    assert __debug__
    a.verify_holdout(part)
    stamp = register()
    print("Result writer", stamp, flush=True)
    both = []
    files = {}
    for b in a.SIZES:
        obj = a.summarize(part, b)
        print(part, b, {c: sum(len(y["seeds"]) for y in x.values()) for c, x in obj["data"].items()}, flush=True)
        both.append(obj)
        dest = a.HERE / part / f"scores-{b}.json"
        blob = json.dumps(obj, default=a.native, sort_keys=True, indent=1, allow_nan=False) + "\n"
        if dest.exists() and part == "test":
            assert dest.read_text() == blob
        else:
            a.write(dest, obj)
        assert dest.read_text() == blob
        files[dest.name] = a.identity(str(dest))
    joint = a.family(both, part)
    path = a.HERE / part / "contrasts.json"
    fixed = convert(joint)
    if not path.exists() or part == "dev":
        a.write(path, fixed)
    saved = f.load(path)
    assert saved == fixed
    for key, row in joint.items():
        for b in a.SIZES:
            assert row[b] == saved[key][str(b)]
        print(
            row["family"],
            key,
            *[
                (b, round(row[b]["joint"]["delta"] * 100, 3), round(row[b]["holm"], 4), row[b].get("pass"))
                for b in a.SIZES
            ],
        )
    files[path.name] = a.identity(str(path))
    record = dict(writer=stamp, part=part, hashes=files)
    f.commit(a.HERE / "serialization" / part / (f.hashof(record) + ".json"), record)
    print(part, "serialized identically to unsorted JSON", f.hashof(record), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("register", "dev", "test"), required=True)
    arg = ap.parse_args()
    if arg.split == "register":
        print(register())
    else:
        run(arg.split)
