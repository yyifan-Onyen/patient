"""Dataset contracts, chronological contexts and SFT export (no API calls)."""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output"
DEFAULT_MODEL = "gpt-5.4-mini-2026-03-17"

ANNOTATION_FILES = {
    "l3": ("l3.jsonl", "l3_profile.jsonl"),
    "l2": ("l2.jsonl", "l2_baselines.jsonl"),
}


def annotation_path(directory: Path, layer: str, *, migrate: bool = False) -> Path:
    """Return a concise annotation path, optionally moving an existing legacy cache."""
    name, legacy_name = ANNOTATION_FILES[layer]
    path = directory / name
    legacy_path = directory / legacy_name
    if migrate and not path.exists() and legacy_path.exists():
        legacy_path.replace(path)
        print(f"[migrate] {legacy_name} -> {name}", flush=True)
    if not path.exists() and legacy_path.exists():
        return legacy_path
    return path

def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value or ""):
        raise ValueError("IDs must contain only letters, digits, dot, underscore, or hyphen")
    return value

def session_id(patient_id: str, session: dict) -> str:
    return safe_id(f"{patient_id}_{session['session_name'].lower().replace(' ', '')}")

def load_sessions(patient_id: str, max_sessions: int | None = None) -> list[dict]:
    """Use transcript-list order, never lexicographic session-name order."""
    raw = load_json(ROOT / "origin" / f"{safe_id(patient_id)}_deid.json")
    sessions = []
    seen = set()
    for session in raw["Transcripts"][:max_sessions]:
        sid = session_id(patient_id, session)
        if sid in seen:
            raise ValueError(f"duplicate session ID: {sid}")
        seen.add(sid)
        path = OUT_DIR / patient_id / f"{sid}_diarized.json"
        record = load_json(path)
        if record.get("session_id") != sid or record.get("patient_id") != patient_id:
            raise ValueError(f"diarized identity mismatch: {path}")
        sessions.append({"session_id": sid, "turns": normalize_turns(record["turns"]),
                         "source_hash": sha256_json(record)})
    if not sessions:
        raise ValueError(f"{patient_id}: no sessions")
    return sessions

SCHEMA_VERSION = "background-v1"
GUIDELINE_VERSION = "session-start-v1"
STATE_VALUES = {"low", "medium", "high"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def version_dir(dataset_version: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", dataset_version or ""):
        raise ValueError("dataset_version must contain only letters, digits, dot, underscore, or hyphen")
    path = OUT_DIR / "transition" / dataset_version
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(value)
    return rows


def normalize_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate turns and retain stable source IDs instead of relying on list offsets."""
    normalized: list[dict[str, Any]] = []
    seen: set[int] = set()
    for offset, turn in enumerate(turns):
        role = turn.get("role")
        text = turn.get("text")
        turn_id = turn.get("turn_id", offset)
        if role not in {"therapist", "patient"}:
            raise ValueError(f"turn {turn_id}: unsupported role {role!r}")
        if not isinstance(turn_id, int) or turn_id in seen:
            raise ValueError(f"turn {turn_id!r}: turn_id must be a unique integer")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"turn {turn_id}: text must be non-empty")
        seen.add(turn_id)
        normalized.append({"turn_id": turn_id, "role": role, "text": text})
    return normalized


def _blocks(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for turn in turns:
        if blocks and blocks[-1]["role"] == turn["role"]:
            blocks[-1]["turns"].append(turn)
        else:
            blocks.append({"role": turn["role"], "turns": [turn]})
    return blocks


def build_interactions(turns: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pair therapist blocks with the immediately following patient block.

    Unpaired material remains in chronological history and is audited, but is never
    converted into a fabricated transition.
    """
    normalized = normalize_turns(turns)
    blocks = _blocks(normalized)
    interactions: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        if block["role"] == "therapist" and i + 1 < len(blocks) and blocks[i + 1]["role"] == "patient":
            patient_block = blocks[i + 1]
            therapist_turns = block["turns"]
            patient_turns = patient_block["turns"]
            interactions.append(
                {
                    "pair_index": len(interactions),
                    "history_before": [dict(turn) for turn in history],
                    "therapist_turn_ids": [turn["turn_id"] for turn in therapist_turns],
                    "patient_turn_ids": [turn["turn_id"] for turn in patient_turns],
                    "therapist_utterance": "\n".join(turn["text"] for turn in therapist_turns),
                    "patient_response": "\n".join(turn["text"] for turn in patient_turns),
                    "current_turns": [dict(turn) for turn in therapist_turns + patient_turns],
                }
            )
            history.extend(dict(turn) for turn in therapist_turns + patient_turns)
            i += 2
            continue

        source_ids = [turn["turn_id"] for turn in block["turns"]]
        issues.append(
            {
                "type": "unpaired_turn_block",
                "role": block["role"],
                "turn_ids": source_ids,
            }
        )
        history.extend(dict(turn) for turn in block["turns"])
        i += 1
    return interactions, issues


def format_turns(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "(no visible dialogue)"
    return "\n".join(
        f"[turn_id={turn['turn_id']}] {turn['role']}: {turn['text']}" for turn in turns
    )


def validate_background_labels(payload: dict[str, Any], fields: tuple[str, ...]) -> None:
    labels = payload.get("labels")
    if not isinstance(labels, dict) or set(labels) != set(fields):
        raise ValueError("labels must contain exactly the expected fields")
    for field in fields:
        item = labels[field]
        if not isinstance(item, dict):
            raise ValueError(f"{field}: label must be an object")
        if set(item) != {"value", "rationale"}:
            raise ValueError(f"{field}: label must contain exactly value and rationale")
        value = item.get("value")
        if value not in STATE_VALUES:
            raise ValueError(f"{field}: invalid value {value!r}")
        rationale = item.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"{field}: rationale must be non-empty")
        if len(rationale) > 500:
            raise ValueError(f"{field}: rationale exceeds 500 characters")


def build_session_contexts(
    *,
    patient_id: str,
    session_id: str,
    turns: list[dict[str, Any]],
    start_after_interactions: int,
    max_transitions: int | None,
    background: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    interactions, issues = build_interactions(turns)
    if start_after_interactions < 0:
        raise ValueError("start_after_interactions cannot be negative")
    if start_after_interactions >= len(interactions):
        return [], {
            "session_id": session_id,
            "interaction_count": len(interactions),
            "included_count": 0,
            "issues": issues + [{"type": "insufficient_interactions_after_start"}],
        }

    selected = interactions[start_after_interactions:]
    if max_transitions is not None:
        selected = selected[:max_transitions]
    contexts: list[dict[str, Any]] = []
    for interaction in selected:
        pair_index = interaction["pair_index"]
        before = interaction["history_before"]
        after = before + interaction["current_turns"]
        context = {
            "patient_id": patient_id,
            "session_id": session_id,
            "transition_id": f"{session_id}:t{pair_index:04d}",
            "before_boundary_id": f"{session_id}:b{pair_index:04d}",
            "after_boundary_id": f"{session_id}:b{pair_index + 1:04d}",
            "therapist_turn_ids": interaction["therapist_turn_ids"],
            "patient_turn_ids": interaction["patient_turn_ids"],
            "therapist_utterance": interaction["therapist_utterance"],
            "patient_response": interaction["patient_response"],
            "history_before": before,
            "visible_after": after,
            "background": background,
            "start_after_interactions": start_after_interactions,
        }
        context["source_hash"] = sha256_json(context)
        contexts.append(context)
    return contexts, {
        "session_id": session_id,
        "interaction_count": len(interactions),
        "included_count": len(contexts),
        "issues": issues,
    }



def assign_splits(
    patient_ids: list[str],
    *,
    seed: int,
    test_patients: list[str],
) -> dict[str, list[str]]:
    ids = sorted(dict.fromkeys(patient_ids))
    if len(ids) < 2:
        raise ValueError("at least two patients are required for train/test patient-level splits")
    unknown = set(test_patients) - set(ids)
    if unknown:
        raise ValueError(f"requested split patients not found: {sorted(unknown)}")

    rng = random.Random(seed)
    remaining = [patient_id for patient_id in ids if patient_id not in test_patients]
    rng.shuffle(remaining)
    default_count = max(1, round(len(ids) * 0.15))
    tests = sorted(dict.fromkeys(test_patients))
    if not tests:
        tests = sorted(remaining[:default_count])
    trains = sorted(patient_id for patient_id in ids if patient_id not in set(tests))
    if not trains or not tests:
        raise ValueError("train and test must each contain at least one patient")
    return {"train": trains, "test": tests}




SFT_HISTORY_PAIRS = 3
RESPONSE_ONLY_FORMAT = "patient-response-only-history3-v1"

RESPONSE_ONLY_SYSTEM_MESSAGE = (
    'You are the patient in the supplied case, not a therapist or assistant. Continue the conversation '
    'in the patient\'s established language and style. Use the supplied background and recent dialogue. '
    'Respond only with the words spoken by the patient, without analysis, annotations or role headers.')

def format_background(background: dict[str, Any]) -> str:
    l3 = background.get("l3", {})
    big_five = l3.get("big_five", {})
    facts = l3.get("case_facts", [])
    fact_text = "; ".join(
        str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in facts
    ) or "(no supported case facts supplied)"
    l3_text = ", ".join(f"{key}: {value}" for key, value in big_five.items())
    l2_text = ", ".join(f"{key}: {value}" for key, value in background.get("l2", {}).items())
    return f"L3 personality proxy: {l3_text}; case facts: {fact_text}\nL2 session-start baseline: {l2_text}"


def build_response_only_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    """Shared S0/P0 input: legal background and dialogue, without any L1 annotations."""
    blocks = _blocks(context["history_before"])
    pairs = [a["turns"] + b["turns"] for a, b in zip(blocks, blocks[1:])
             if a["role"] == "therapist" and b["role"] == "patient"]
    history = "\n\n".join(format_turns(p) for p in pairs[-SFT_HISTORY_PAIRS:]) or "(no completed interactions)"
    text = ("Fixed starting background:\n" + format_background(context["background"])
            + "\n\nRecent dialogue history (up to 3 complete interactions):\n" + history
            + "\n\nTherapist current utterance:\n" + context["therapist_utterance"])
    return [{"role": "system", "content": RESPONSE_ONLY_SYSTEM_MESSAGE},
            {"role": "user", "content": text}]


def validate_messages(messages: list[dict[str, str]], *, variant: str = "response-only") -> None:
    if variant != "response-only":
        raise ValueError(f"Unknown SFT variant: {variant}")
    if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("messages must have system/user/assistant roles")
    if any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages):
        raise ValueError("every message content must be non-empty text")


def fixed_background(l3: dict[str, Any], l2: dict[str, Any]) -> dict[str, Any]:
    return {
        "l3": {
            "big_five": {key: item["value"] for key, item in l3["labels"].items()},
            "case_facts": l3["case_facts"],
        },
        "l2": {key: item["value"] for key, item in l2["labels"].items()},
        "l3_hash": sha256_json(l3),
        "l2_hash": sha256_json(l2),
    }
