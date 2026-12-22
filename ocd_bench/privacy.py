"""Privacy scan (GOAL §4.1): word 8-gram overlap between synthetic bench text and real session text.

The scan runs on the server. It reads the private folders named in the config, but it returns and prints only counts
and the IDs of synthetic texts that overlap: no real text and no real file name is ever printed or stored. Errors
while reading a real file are counted, never shown. An n-gram counts only if it has at least ``min_content`` words
outside a list of common words, so stock phrases ("i don't know what to do") are not flagged.
"""

import json
import re
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from ocd_bench.store import digest

N = 8
MIN_CONTENT = 3
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".tsv", ".srt", ".vtt", ".json", ".jsonl", ".docx"}
TOKEN = re.compile(r"[a-z0-9']+|[一-鿿]")
COMMON = set(
    """a an the and or but if so to of in on at for with from by as is are was were be been being am i you he she it we
    they me him her us them my your his its our their this that these those there here what which who whom whose when
    where why how not no yes do does did done have has had having can could will would shall should may might must
    just very really too also then than now well oh um uh like know think get got go going gonna want say said tell
    told about up down out over again more most some any all one two lot bit kind sort thing things something
    anything nothing way time times day days week yeah okay ok right sure maybe because don't i'm it's that's can't
    didn't doesn't i've i'll you're""".split()
)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def ngrams(words: list[str], n: int = N) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def informative(gram: tuple[str, ...], min_content: int = MIN_CONTENT) -> bool:
    return sum(w not in COMMON for w in gram) >= min_content


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def file_texts(path: Path) -> Iterator[str]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        yield from strings(json.loads(path.read_text(errors="ignore")))
    elif suffix == ".jsonl":
        for line in path.read_text(errors="ignore").splitlines():
            if line.strip():
                yield from strings(json.loads(line))
    elif suffix == ".docx":
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode(errors="ignore")
        yield re.sub(r"<[^>]+>", " ", xml)
    else:
        yield path.read_text(errors="ignore")


def real_ngrams(folders: Iterable[Path]) -> tuple[set[tuple[str, ...]], dict[str, int]]:
    grams: set[tuple[str, ...]] = set()
    stats = {"files": 0, "unreadable": 0}
    for folder in folders:
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            stats["files"] += 1
            try:
                for text in file_texts(path):
                    grams |= {g for g in ngrams(tokens(text)) if informative(g)}
            except Exception:  # never re-raise: the error message could quote the real file
                stats["unreadable"] += 1
    stats["ngrams"] = len(grams)
    return grams, stats


def overlaps(synthetic: dict[str, str], real: set[tuple[str, ...]]) -> dict[str, int]:
    """Synthetic text id -> number of informative 8-grams shared with real text (ids with no overlap are omitted)."""
    out = {}
    for key, text in synthetic.items():
        hits = sum(1 for g in ngrams(tokens(text)) if informative(g) and g in real)
        if hits:
            out[key] = hits
    return out


def synthetic_texts(cards: dict[str, dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, str]:
    """Every synthetic string of a split, keyed by a stable id (card fields, prefix turns, therapist lines)."""
    out = {}
    for pid, card in cards.items():
        fields = {k: v for k, v in card.items() if k not in ("patient_id", "split")}
        for i, text in enumerate(strings(fields)):
            out[f"{pid}/card/{i}"] = text
    for item in items:
        for turn in item["prefix"]:  # prefixes repeat across a patient's items; key each turn by its content
            out[f"{item['patient_id']}/prefix/{digest(turn['text'])[:10]}"] = turn["text"]
        out[f"{item['item_id']}/line_a"] = item["line_a"]
        out[f"{item['item_id']}/line_b"] = item["line_b"]
    return out
