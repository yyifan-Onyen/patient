"""File I/O, content hashes and resumable stages.

Every stage product records the hash of its inputs. Re-running a stage with the same inputs returns the stored
result; a stored result with different inputs is an error (each run writes to its own folder, nothing is overwritten).
Long stages are split into chunks so that an interrupted stage resumes from the first missing chunk.
"""

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


class StaleResultError(RuntimeError):
    """A stored stage product was computed from different inputs."""


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_json(path: str | Path, value: Any) -> None:
    _atomic_write(Path(path), json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> None:
    _atomic_write(Path(path), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path: str | Path) -> list[Any]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cached(path: str | Path, inputs: Any, compute: Callable[[], T]) -> T:
    """Return the product stored at ``path`` for these inputs, computing and storing it if absent."""
    path = Path(path)
    key = digest(inputs)
    if path.exists():
        record = read_json(path)
        if record.get("input_hash") != key:
            raise StaleResultError(f"{path} was computed from other inputs; use a new run folder")
        return record["result"]
    result = compute()
    write_json(path, {"input_hash": key, "result": result})
    return result


def chunked(folder: str | Path, items: Sequence[Any], size: int, compute: Callable[[list[Any]], list[T]]) -> list[T]:
    """Apply ``compute`` to consecutive chunks of ``items`` (one result per item), storing each chunk on disk."""
    if size < 1:
        raise ValueError("chunk size must be positive")
    folder = Path(folder)
    out: list[T] = []
    for start in range(0, len(items), size):
        part = list(items[start : start + size])

        def run(part: list[Any] = part) -> list[T]:
            result = compute(part)
            if len(result) != len(part):
                raise RuntimeError("A chunk must return one result per item")
            return result

        out.extend(cached(folder / f"chunk-{start // size:05d}.json", part, run))
    return out
