"""Check coverage and visible synthetic prompt text without exporting it."""

import argparse
import re
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .assessment import input_text
from .freeze import commit, hashof, load
from .results import material
from .sample import OUT, ROOT
from .task import cards, cases, user

DEST = OUT / "materials" / "prompts.json"
SPLITS = {"pilot": 32, "train": 256, "tune": 112, "dev": 60, "test": 240}
PROSE = {"dev": 239, "test": 954}
MODELS = (
    "Qwen3-4B",
    "Qwen3-8B",
    "Qwen3-14B",
    "gpt-oss-20b",
    "OLMo-2-1124-7B-Instruct",
    "Mistral-Small-3.2-24B",
    "granite-3.3-8b-instruct",
)
RISK = {
    "email": (r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", "demo@example.org"),
    "url": (r"\b(?:www\.|https?://)\S+", "https://example.org/"),
    "tel": (r"(?<!\w)(?:\+?\d[\s().-]*){9,14}\d(?!\w)", "(555) 010-2828"),
    "street": (r"\b\d{1,5} +[a-z]+(?: +[a-z]+)? +(?:street|road|lane|drive|boulevard|avenue)\b", "12 Fictional Lane"),
    "file": (r"\b(?:MRN|SSN|medical record number|social security)\s*[#:=-]?\s*\d+", "MRN: 123456"),
}


def licenses():
    out = {}
    for m in MODELS:
        (p,) = (ROOT / "models").glob(f"{m}-????????")
        loc = p / "LICENSE"
        if loc.exists():
            text = loc.read_text()[:200]
            assert "Apache License" in text and "Version 2.0" in text
        else:
            loc = p / "README.md"
            assert "license: apache-2.0" in loc.read_text()[:2000].lower()
        out[m] = dict(revision=p.name[-8:], source=loc.name, sha=sha256(loc.read_bytes()).hexdigest())
    return out


def screen(texts):
    checks = {k: re.compile(p, re.I) for k, (p, v) in RISK.items()}
    for k, (_, v) in RISK.items():
        assert checks[k].search(v)
    flags = Counter()
    for text in texts:
        for key, rule in checks.items():
            flags[key] += int(bool(rule.search(text)))
    return dict(total=len(texts), unique=len(set(texts)), sha=hashof(texts), flags=dict(flags))


def selection(part, rows):
    # Independently reconstruct R8 survivors and tabulate losses in order.
    import json

    from .task import standard
    from .transfer import words

    src = Path(f"data/bench-v6/items-{part}.jsonl")
    steps = Counter()
    kept = []
    for item in map(json.loads, src.open()):
        if item["family"] != "R8":
            continue
        steps["all"] += 1
        a, b = item["line_a"], item["line_b"]
        ta, tb = map(words, (a, b))
        delta = [(u, v) for u, v in zip(ta, tb, strict=False) if u != v]
        if len(ta) != len(tb) or len(delta) != 1:
            continue
        x, y = delta[0]
        steps["one"] += 1
        last = item["prefix"][-1]
        if last["speaker"] != "patient":
            continue
        steps["speaker"] += 1
        u = last["text"]
        px, py = (re.compile(r"\b" + re.escape(v) + r"\b", re.I) for v in (x, y))
        if len(px.findall(u)) != 1 or y in words(u) or ta.count(x) != 1 or tb.count(y) != 1:
            continue
        steps["unique"] += 1
        if any(re.fullmatch("[a-z0-9]+", v) is None for v in (x, y)):
            continue
        steps["word"] += 1
        if px.sub("___", a) != py.sub("___", b):
            continue
        steps["frame"] += 1
        if standard(u) == standard(px.sub(lambda m, y=y: y.capitalize() if m[0].istitle() else y, u)):
            continue
        steps["kept"] += 1
        kept.append(item["item_id"])
    assert len(kept) == len(set(kept))
    assert kept == [r["group"] for r in rows[::4]]
    return dict(steps)


def analyze():
    assert __debug__
    results = {}
    all_ids = set()
    basis = {}
    for split, n in SPLITS.items():
        base = cases(split)
        ids = {r["source"] for r in base}
        assert len(ids) == n and not ids & all_ids
        all_ids |= ids
        held = split in PROSE
        assert len(base) == n * (16 if held else 4)
        item = {"profiles": len(ids)}
        if not held:
            item["main"] = screen([user(r) for r in base])
        else:
            for condition in ("main", "paraphrase", "prose", "dialogue", "probe", "unknown", "refuse", "clarify"):
                rows = material(split, condition)
                sources = {r["source"] for r in rows}
                assert sources <= ids
                expected = (
                    4 * PROSE[split]
                    if condition == "prose"
                    else 4 * {"dev": 43, "test": 157}[split]
                    if condition == "dialogue"
                    else len(base) // 4
                    if condition in ("unknown", "refuse", "clarify")
                    else len(base)
                )
                assert len(rows) == expected, (split, condition, len(rows))
                texts = [input_text(r, "base", condition) for r in rows]
                item[condition] = dict(**screen(texts), profiles=len(sources))
                if condition == "dialogue":
                    item[condition]["filter"] = selection(split, rows)
                    print(split, item[condition]["filter"])
                if condition == "main":
                    assert texts == [user(r) for r in base]
        results[split] = item
    for part, n in (("train", 400), ("dev", 60), ("test", 240)):
        rows = cards(part)
        assert len(rows) == n
        basis[part] = hashof(rows)
    assert len(all_ids) == 700
    libs = ("numpy", "scipy", "torch", "transformers", "peft", "trl", "vllm")
    return dict(
        results=results,
        assets=licenses(),
        cards=basis,
        versions={k: version(k) for k in libs},
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def display(data):
    total = Counter()
    count = 0
    for part, blocks in data["results"].items():
        print(
            part,
            blocks["profiles"],
            {k: [v["total"], v["unique"], v.get("profiles")] for k, v in blocks.items() if k != "profiles"},
        )
        for k, v in blocks.items():
            if k == "profiles":
                continue
            total.update(v["flags"])
            count += v["total"]
    print(data["versions"])
    print(count, dict(total), hashof(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "save", "verify"))
    args = parser.parse_args()
    data = analyze()
    if args.action == "save":
        commit(DEST, data)
    if args.action != "audit":
        assert load(DEST) == data
    display(data)
