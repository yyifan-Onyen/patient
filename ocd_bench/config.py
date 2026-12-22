"""Experiment configuration: one YAML file per experiment under configs/.

A file may name a parent with ``extends`` (a path relative to the file); mappings are merged recursively and the
child wins. String values may reference other values as ``${a.b}``; references are resolved after merging, so a child
can override a value that the parent's references use.
"""

import re
from pathlib import Path
from typing import Any

import yaml

from ocd_bench.store import digest

REFERENCE = re.compile(r"\$\{([A-Za-z0-9_.\-]+)\}")
MAX_DEPTH = 32


def merge(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def lookup(root: dict[str, Any], dotted: str) -> Any:
    node: Any = root
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Unknown config reference ${{{dotted}}}")
        node = node[part]
    return node


def resolve(node: Any, root: dict[str, Any], depth: int = 0) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError("Config references form a cycle")
    if isinstance(node, dict):
        return {key: resolve(value, root, depth) for key, value in node.items()}
    if isinstance(node, list):
        return [resolve(value, root, depth) for value in node]
    if isinstance(node, str):
        whole = REFERENCE.fullmatch(node)
        if whole:
            return resolve(lookup(root, whole.group(1)), root, depth + 1)
        return REFERENCE.sub(lambda m: str(resolve(lookup(root, m.group(1)), root, depth + 1)), node)
    return node


def load_raw(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return merge(load_raw((path.parent / parent).resolve()), raw)


def load(path: str | Path) -> dict[str, Any]:
    """Load, merge and resolve a config; ``_source`` and ``_hash`` record which file and values a stage used."""
    path = Path(path).resolve()
    raw = load_raw(path)
    config = resolve(raw, raw)
    config["repo"] = str(Path(__file__).resolve().parents[1])
    config["_source"] = str(path)
    config["_hash"] = digest(raw)
    return config
