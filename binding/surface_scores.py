"""Read printed policy scores, seed contrasts and upper bounds back from TeX."""

import argparse
import re
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from .freeze import commit, hashof, load
from .sample import OUT

PAPER = Path("docs/paper/binding")
DISPLAY = {
    "Instruction": "frozen/base",
    "Persona": "frozen/persona",
    "Explicit rules": "frozen/rules",
    "BM25": "frozen/bm25",
    "SFT": "base/sft",
    "DPO": "base/dpo",
    "PPO": "base/ppo",
    "Vanilla GRPO": "base/vanilla",
    "Uniform": "base/uniform",
    "Difficulty": "base/hard",
    "Uncertainty": "base/uncertain",
    "Matched": "base/exact",
    "Shuffled": "base/shuffle",
    "Paired": "base/paired",
    "Frozen recall": "frozen/recall",
    "Recall, vanilla": "recall/vanilla",
    "Recall, paired": "recall/paired",
    "Recall, shuffled": "recall/shuffle",
}
MATCH = {
    "Direct, shuffled": "base/shuffle",
    "Direct, vanilla": "base/vanilla",
    "Direct, matched": "base/exact",
    "Recall, shuffled": "recall/shuffle",
    "Recall, vanilla": "recall/vanilla",
}
RISKS = {"Reject": "main_misreject", "Other": "main_outside", "Disclose": "refuse_leak"}
PRIMARY = "base/paired vs base/shuffle"
SIZES = ("4", "8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def printed(x, value, places=2):
    assert re.fullmatch(r"[-+]?\d+\.\d{" + str(places) + "}", x)
    assert abs(float(x) - 100 * value) <= 0.5 * 10 ** (-places) + 1e-9, (x, value)


def close(a, b):
    assert abs(a - b) < 1.0e-11, (a, b)


def rows(text):
    s = text.split("\n" + r"\midrule" + "\n")
    assert len(s) == 2
    block = s[1].split(r"\bottomrule", 1)[0]
    for line in block.splitlines():
        if line.startswith(r"\addlinespace"):
            continue
        assert line.endswith(r"\\")
        yield line[:-2].split(" & ")


def summary(text, reports, part):
    seen = set()
    for label, *numbers in rows(text):
        name = DISPLAY[label]
        assert name not in seen
        seen.add(name)
        assert len(numbers) == 8
        for j, b in enumerate(SIZES):
            z = reports[b]["results"][name]
            for i, k in enumerate(("confirmed", "corrected", "misreject", "joint")):
                unpooled = z["unpooled"][k]
                assert len(unpooled) == 3
                avg = fmean(unpooled)
                close(avg, z["avg"][k])
                printed(numbers[4 * j + i], avg, 1)
    assert seen == set(DISPLAY.values()) - ({"base/ppo"} if part == "dev" else set())
    return 8 * len(seen)


def trials(tables, reports, episodes):
    seen = set()
    checks = 0
    for s in tables:
        for method, *numbers in rows(s):
            name = re.fullmatch(r"\\texttt\{([^}]+)\}", method)[1]
            assert name not in seen
            seen.add(name)
            assert len(numbers) == 8
            for j, b in enumerate(SIZES):
                chunk = numbers[4 * j : 4 * (j + 1)]
                z = reports[b]["results"].get(name)
                if z is None:
                    assert b == "8" and name.startswith("legacy/") and chunk == ["--"] * 4
                    continue
                assert z["seeds"] == [27, 37, 47] and z["n"] * 4 == z["episodes"] == episodes
                vals = z["unpooled"]["joint"]
                close(fmean(vals), fmean(z["sources"].values()))
                assert len(z["sources"]) == episodes // 4
                for v in vals:
                    x = v * episodes * 4096
                    assert abs(round(x) - x) < 1.0e-8 and 0 <= v <= 1
                for x, v in zip(chunk, [*vals, fmean(vals)], strict=True):
                    printed(x, v)
                    checks += 1
    assert seen == set.union(*(set(reports[b]["methods"]) for b in SIZES))
    return checks


def contrasts(tex, report, primary):
    types = list(rows(tex))
    assert len(types) == 10
    both = [primary[b]["joint"]["p"] for b in SIZES]
    for i, (size, comparison, *values) in enumerate(types):
        b = SIZES[i // 5]
        assert size == (b + "B" if i % 5 == 0 else "")
        assert len(values) == 7 and comparison == list(MATCH)[i % 5]
        other = MATCH[comparison]
        name = other.split("/")[0] + "/paired"
        key = name + " vs " + other
        contrast = report[b]["comparisons"][key]["main_joint"]
        a, c = (report[b]["results"][m]["unpooled"]["joint"] for m in [name, other])
        seeds = [x - y for x, y in zip(a, c, strict=True)]
        for x, y in zip(seeds, contrast["seeds"], strict=True):
            close(x, y)
        close(fmean(seeds), contrast["delta"])
        for x, v in zip(values[:6], [*seeds, fmean(seeds), contrast["lo"], contrast["hi"]], strict=True):
            printed(x, v)
        p = contrast["p"]
        if key == PRIMARY:
            p = min(1.0, max(2 * min(both), p))
            close(p, primary[b]["holm"])
        assert values[-1] == ("$<.001$" if p < 0.001 else format(p, ".3f"))
    return 7 * len(types)


def errors(tex, report, primary):
    lines = list(rows(tex))
    assert len(lines) == 3 and [r[0] for r in lines] == list(RISKS)
    for label, *numbers in lines:
        key = RISKS[label]
        assert len(numbers) == 4
        for i, b in enumerate(SIZES):
            z = report[b]["comparisons"][PRIMARY][key]
            printed(numbers[2 * i], z["delta"])
            printed(numbers[2 * i + 1], z["upper"])
            assert primary[b]["gates"][key] == (z["upper"] <= 0.02)
    return 12


def run(part):
    assert __debug__
    data = OUT / "display" / f"main-{part}.json"
    d = load(data)
    assert d["split"] == part
    report = d["results"]
    ep = dict(dev=240, test=960)[part]
    assert all(report[b]["n"] == ep for b in SIZES)
    methods = ["main", "runs-0", "contrasts"]
    if part == "test":
        assert all(d["primary"][b]["complete"] for b in SIZES)
        methods.extend(["risks", "runs-1"])
    files = {k: PAPER / ("crossed-" + k + ".tex") for k in methods}
    texts = {k: f.read_text() for k, f in files.items()}
    label = dict(dev="development", test="test")[part]
    assert all(label + " episodes" in t for k, t in texts.items() if k != "risks")
    checks = {}
    checks["summary"] = summary(texts["main"], report, part)
    checks["trials"] = trials([t for k, t in texts.items() if k.startswith("runs-")], report, ep)
    checks["contrasts"] = contrasts(texts["contrasts"], report, d["primary"])
    if part == "test":
        checks["risks"] = errors(texts["risks"], report, d["primary"])
    out = dict(
        part=part,
        checks=checks,
        files={n: digest(f) for n, f in files.items()},
        analysis=digest(data),
        code=digest(Path(__file__)),
    )
    commit(OUT / "display" / "surface" / part / (hashof(out) + ".json"), out)
    print(part, checks, hashof(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev", "test"))
    run(parser.parse_args().part)
