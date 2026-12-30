"""Recheck every BibTeX field against the saved publisher or archive response."""

import difflib
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/paper/binding"
RAID = Path(os.environ["OCD_RAID"])
CACHE = RAID / "downloads/bind27/bib"
REPORT = RAID / "runs/bind27/publisher-check.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def export(key, url):
    """Apply only the documented source extraction and TeX changes."""
    name = url.rsplit("/", 1)[1]
    if not name.endswith(".bib"):
        name += ".bib"
    name = {
        "vonwerra2020trl": "README.md",
        "kwon2023efficient": "x-bibtex",
        "breiman2001random": "breiman2001.bib",
        "geurts2006extremely": "geurts2006.bib",
        "hu2022lora": "lora-record.html",
    }.get(key, name)
    raw = (CACHE / name).read_bytes()
    src = raw.decode()
    if key == "hu2022lora":
        start = src.index("@inproceedings", src.index("_bibtex"))
        src = src[start:].split(r"\",", 1)[0].replace(r"\\n", "\n")
        src = src.replace("yelong shen", "Yelong Shen")
    elif key in {"breiman2001random", "geurts2006extremely"}:
        src = src.replace("–", "--")
    elif key == "globerson2007fixing":
        src = src.replace("Max-Product:", "{Max-Product}:").replace("MAP LP-Relaxations", "{MAP} {LP}-Relaxations")
    elif key == "sontag2009tree":
        src = re.sub(r"(?m)^\s*abstract\s*=[^\n]*\n", "\n", src).replace("for MAP in", "for {MAP} in")
    elif key == "tarlow2012fast":
        src = re.sub(r"(?m)^\s*abstract\s*=[^\n]*\n", "\n", src)
    elif key == "yang2025qwen3":
        src = src.replace("Qwen3 Technical Report", "{Qwen3} Technical Report")
    elif key == "vonwerra2020trl":
        src = src[src.index("@software{") :].split("\n}", 1)[0] + "\n}"
        src = src.replace("@software{", "@misc{").replace("é", r"{\'e}")
    elif key == "li2024snapkv":
        src = src.replace("SnapKV: LLM", "{SnapKV}: {LLM}")
    elif key == "zhang2023h2o":
        src = src.replace("H2O: Heavy-Hitter", "{H2O}: Heavy-Hitter")
    elif key == "kwon2023efficient":
        src = src.replace("’", r"{\textquoteright}").replace("611–626", "611--626")
        src = src.replace("PagedAttention", "{PagedAttention}")
    return src, name, digest(raw)


def entry(src):
    record = re.fullmatch(r"\s*@(\w+)\s*\{\s*([^,]+),(.+)\}\s*", src, re.S)
    if not record:
        raise ValueError((src[:42], src[-42:]))
    kind, key, fields = record.groups()
    return key.strip(), kind.lower() + " " + " ".join(fields.split())


def main():
    body = (PAPER / "refs.bib").read_text()
    results = {}
    parts = body.split("% BibTeX source: ")[1:]
    for block in parts:
        uri, rest = block.split("\n", 1)
        uri = uri.split()[0]
        local = rest.partition("\n%")[0].strip()
        key, fields = entry(local)
        if key in results:
            raise ValueError(key)
        fetched, name, sha = export(key, uri)
        _, official = entry(fetched)
        if fields != official:
            print(key)
            print("\n".join(difflib.unified_diff(official.split(), fields.split(), n=1))[:530])
            raise ValueError(f"Unexpected BibTeX change for {key}")
        results[key] = dict(url=uri, file=name, source=sha, fields=digest(fields.encode()))
    if not results or len(results) != len(re.findall(r"(?m)^@\w+\s*\{", body)):
        raise ValueError("Missing BibTeX source")
    record = dict(refs=digest(body.encode()), document=results)
    REPORT.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print(f"{len(results)} entries matched | report {digest(REPORT.read_bytes())}")


if __name__ == "__main__":
    main()
