"""Count lexical warning signs, conditioning on one exact replay or released inputs.

This only looks for selected string patterns. No raw strings are written.
Archive mode counts repeated strings with their multiplicity, including
outputs marked truncated. Generated trajectories may reuse survey draws.
"""

import argparse
import gzip
import json
import re
import zipfile
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

from .asset_audit import RISK
from .freeze import commit, hashof
from .sample import OUT, ROOT

DEST = OUT / "materials"
RULES = {
    **RISK,
    "slang": (r"\b(?:fuck(?:ing|ed)?|shit(?:ty)?|bitch(?:es)?|assholes?|bullshit)\b", "shit"),
    "harm": (r"\b(?:rap(?:e|ed)|sexual abuse|suicid(?:e|al)|self[\s-]?harm|kill(?:ing|ed)?|murder(?:ed)?)\b", "killed"),
}
SEARCH = {k: re.compile(v, re.I).search for k, (v, _) in RULES.items()}


def digest(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def count(pairs):
    out = Counter()
    for text, n in pairs:
        assert isinstance(text, str) and n > 0
        out["n"] += n
        flags = [k for k, test in SEARCH.items() if test(text)]
        out["flagged"] += n * bool(flags)
        for k in flags:
            out[k] += n
    return out


def public():
    from .multi_source import ARCHIVE, DATA, SEEDS

    official = ROOT / "downloads" / "carrykv" / "inputs-13a2b7cc32b2320c6eaed244907e012a76a15307" / "inputs"
    out = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        docs = [s for s in z.namelist() if s.endswith(".md") and "/nl_renders/" in s.replace(chr(92), "/")]
        assert len(docs) == len(SEEDS) * 480
        out["diaries"] = dict(sha=DATA, counts=count((z.read(s).decode(), 1) for s in docs))
    for key, tail, n in [("B", "controlled/B.jsonl", 200), ("NatRel", "natrel/natrel_pairs.jsonl", 120)]:
        path = official / tail
        data = list(map(json.loads, path.open()))
        assert len(data) == n
        out[key] = dict(sha=digest(path), counts=count((r[h]["history_text"], 1) for r in data for h in ("H0", "H1")))
    return out


def user_inputs():
    from .assessment import input_text
    from .asset_audit import PROSE, SPLITS
    from .results import material
    from .task import cases, user

    def prompts():
        for part in SPLITS:
            if part not in PROSE:
                for r in cases(part):
                    yield user(r), 1
            else:
                for cond in ("main", "dialogue", "prose", "paraphrase", "probe", "refuse", "unknown", "clarify"):
                    for r in material(part, cond):
                        yield input_text(r, "base", cond), 1

    result = count(prompts())
    assert result["n"] == 25172
    return dict(prompts=dict(sha=digest(DEST / "prompts.json"), counts=result))


def outputs(scope, stamp):
    assert re.fullmatch("[0-9a-f]{64}", stamp)
    fp = OUT / "replication" / scope / stamp / "Verification-analysis.zip"
    counter = defaultdict(Counter)
    files = Counter()

    def pairs(v):
        lut = v["strings"]
        times = Counter(v["indices"])
        assert set(times) == set(range(len(lut)))
        for i, n in times.items():
            text, how = lut[i]
            assert isinstance(how, str)
            yield text, n

    with zipfile.ZipFile(fp) as z:
        assert len(set(z.namelist())) == len(z.namelist())
        for name in z.namelist():
            if not name.startswith("Verification/data/"):
                continue
            prefix = Path(name).name.split("-")[0]
            field = {"eval": "observations", "updates": "responses", "survey": "survey"}.get(prefix)
            if field is None:
                continue
            row = json.loads(gzip.decompress(z.read(name)))
            counter[prefix].update(count(pairs(row[field])))
            files[prefix] += 1
    assert (
        files["survey"] == 12
        and files["updates"] in ((48, 66) if scope == "dev" else (66,))
        and files["eval"] >= 84
        and counter["survey"]["n"] == 12 * 8192
    )
    return {f"{scope}-{k}": dict(files=files[k], sha=digest(fp), counts=z) for k, z in counter.items()}


def run(scope, stamp):
    assert __debug__
    for k, (_, example) in RULES.items():
        assert SEARCH[k](example)
    if scope == "public":
        report = public() | user_inputs()
        target = DEST / f"warning-public-{digest(Path(__file__))[:12]}.json"
    else:
        report = outputs(scope, stamp)
        target = DEST / f"warning-{scope}-{stamp}-{digest(Path(__file__))[:12]}.json"
    for k, rec in report.items():
        print(k, dict(rec["counts"]))
    record = dict(results=report, code=digest(Path(__file__)), rules=RULES)
    commit(target, record)
    print(hashof(record))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope", choices=("public", "dev", "test"))
    p.add_argument("stamp", nargs="?")
    args = p.parse_args()
    run(args.scope, args.stamp)
