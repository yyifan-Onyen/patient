#!/usr/bin/env python3
"""Export verbatim patient replies from a frozen interview cohort. Runs offline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ANNOTATION_ROOT = Path(__file__).resolve().parent
SFT_ROOT = ANNOTATION_ROOT.parent / "patient_sft"
sys.path.insert(0, str(ANNOTATION_ROOT / "scripts"))

from dataset import (
    RESPONSE_ONLY_FORMAT, SFT_HISTORY_PAIRS,
    annotation_path, assign_splits, build_session_contexts, build_response_only_messages, fixed_background,
    load_json, load_sessions, read_jsonl, sha256_json, sha256_text, validate_messages, write_json, write_jsonl,
)


def dataset_entry(file_name: str) -> dict:
    return {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {
            "role_tag": "role", "content_tag": "content",
            "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system",
        },
    }


def patient_contexts(source_dir: Path, patient_id: str, manifest: dict) -> list[dict]:
    """Rebuild the frozen exchanges using only the original speech and starting backgrounds."""
    directory = source_dir / "patients" / patient_id
    limits = manifest["limits"]
    sessions = load_sessions(patient_id, limits["max_sessions"])
    sources = [{"session_id": s["session_id"], "sha256": s["source_hash"]} for s in sessions]
    if sources != manifest["sources"][patient_id]:
        raise ValueError(f"{patient_id}: source sessions differ from the annotation manifest")
    profiles = read_jsonl(annotation_path(directory, "l3"))
    if len(profiles) != 1 or profiles[0]["patient_id"] != patient_id:
        raise ValueError(f"{patient_id}: expected one patient profile")
    profile = profiles[0]
    records = read_jsonl(annotation_path(directory, "l2"))
    baselines = {r["session_id"]: r for r in records}
    if len(baselines) != len(records):
        raise ValueError(f"{patient_id}: repeated session baseline")
    contexts = []
    for index, session in enumerate(sessions):
        sid = session["session_id"]
        baseline = baselines.pop(sid, None)
        background = fixed_background(profile, baseline) if baseline is not None else {}
        rows, _ = build_session_contexts(
            patient_id=patient_id, session_id=sid, turns=session["turns"],
            start_after_interactions=manifest["start_rule"]["skip_complete_interactions"],
            max_transitions=limits["max_transitions_per_session"], background=background,
        )
        if not rows:
            if index == 0 or baseline is not None:
                raise ValueError(f"{sid}: invalid starting prefix or unexpected baseline")
            continue
        prefix_hash = sha256_json(rows[0]["history_before"])
        if index == 0 and (profile["session_id"] != sid or profile["source_hash"] != prefix_hash):
            raise ValueError(f"{sid}: stale patient profile")
        if (baseline is None or baseline["patient_id"] != patient_id
                or baseline["l3_hash"] != background["l3_hash"] or baseline["source_hash"] != prefix_hash):
            raise ValueError(f"{sid}: missing or stale session baseline")
        contexts.extend(rows)
    if baselines or not contexts:
        raise ValueError(f"{patient_id}: session baselines do not match the available exchanges")
    return contexts


def patient_rows(source_dir: Path, patient_id: str, manifest: dict, *,
                 variant: str = "response-only", metadata_rows: list[dict] | None = None) -> list[dict]:
    rows = []
    for context in patient_contexts(source_dir, patient_id, manifest):
        reply = context["patient_response"]
        messages = build_response_only_messages(context) + [{"role": "assistant", "content": reply}]
        validate_messages(messages, variant=variant)
        row = {"messages": messages}
        rows.append(row)
        if metadata_rows is not None:
            metadata_rows.append({
                "patient_id": patient_id, "session_id": context["session_id"],
                "transition_id": context["transition_id"], "context_source_hash": context["source_hash"],
                "response_sha256": sha256_text(reply), "row_sha256": sha256_json(row),
            })
    return rows


def validate_splits(splits: dict, *, allowed_patients: set[str] | None = None) -> None:
    """Reject overlap, repeated patients, and references outside the annotation scope."""
    for split in ("train", "test"):
        patients = splits[split]
        if not isinstance(patients, list) or not patients or not all(isinstance(p, str) for p in patients):
            raise ValueError("Train and test must each contain at least one patient")
        if len(patients) != len(set(patients)):
            raise ValueError(f"Duplicate patients in {split} split")
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError("Train/test patient leakage in split")
    if allowed_patients is not None and set(splits["train"] + splits["test"]) - allowed_patients:
        raise ValueError("Output split contains patients outside the source manifest")


def prepare_data(
    source_dir: Path, output_dir: Path, *, complete_patients_only: bool = False,
    split_from: Path | None = None,
    variant: str = "response-only",
) -> dict:
    if variant != "response-only":
        raise ValueError(f"Unknown SFT variant: {variant}")
    manifest = load_json(source_dir / "manifest.json")
    source_splits = manifest["splits"]
    validate_splits(source_splits)
    allowed_patients = set(source_splits["train"] + source_splits["test"])
    provenance = {
        "source_dir": str(source_dir.resolve()),
        "source_manifest_sha256": sha256_json(manifest),
        "split_mode": "complete_patients_only" if complete_patients_only else "source_manifest",
        "seed": manifest["seed"],
        "sft_format": RESPONSE_ONLY_FORMAT,
        "history_pairs": SFT_HISTORY_PAIRS,
    }
    frozen_path = output_dir / "split_manifest.json"
    frozen = load_json(frozen_path) if frozen_path.exists() else None
    # The manifest hash identifies the source even after the project directory moves.
    if frozen and any(frozen.get(k) != v for k, v in provenance.items() if k != "source_dir"):
        raise ValueError("Dataset source, split mode or SFT format changed; choose a new output directory")
    reference = None
    split_reference = frozen.get("split_reference") if frozen else None
    if split_from is not None:
        reference = load_json(split_from)
        # Target format may change; source data and patient-selection policy may not.
        keys = ("source_manifest_sha256", "split_mode", "seed")
        if any(reference.get(key) != provenance[key] for key in keys):
            raise ValueError("Referenced split has a different source, split mode or seed")
        validate_splits(reference["splits"], allowed_patients=allowed_patients)
        if frozen and reference["splits"] != frozen["splits"]:
            raise ValueError("Referenced split differs from the frozen output split")
        split_reference = {"path": str(split_from.resolve()), "sha256": sha256_json(reference)}
    selection = frozen or reference
    if selection is None and "l1" in manifest.get("annotation", {}).get("order", []):
        raise ValueError("First response-only export requires --split-from to preserve the frozen patient split")
    if selection:
        splits = selection["splits"]
        validate_splits(splits, allowed_patients=allowed_patients)
        candidates = sorted(set(splits["train"] + splits["test"]))
        excluded = selection.get("excluded_patients", {})
    else:
        candidates = sorted(set(source_splits["train"] + source_splits["test"]))
        excluded = {}
    by_patient = {}
    metadata_by_patient = {}
    for patient_id in candidates:
        try:
            metadata_by_patient[patient_id] = []
            by_patient[patient_id] = patient_rows(
                source_dir, patient_id, manifest, variant=variant,
                metadata_rows=metadata_by_patient[patient_id])
        except (OSError, ValueError, KeyError) as exc:
            if not complete_patients_only or selection:
                raise ValueError(f"{patient_id}: cannot build complete patient data: {exc}") from exc
            excluded[patient_id] = str(exc)
    if not selection:
        splits = (assign_splits(list(by_patient), seed=manifest["seed"], test_patients=[])
                  if complete_patients_only else source_splits)
    validate_splits(splits, allowed_patients=allowed_patients)
    rows = {split: [r for pid in splits[split] for r in by_patient[pid]] for split in ("train", "test")}
    if not all(rows.values()):
        raise ValueError("Train and test must each contain samples")
    for patient_id, records in by_patient.items():
        if len(metadata_by_patient[patient_id]) != len(records):
            raise ValueError(f"{patient_id}: response-only provenance rows do not match samples")
    # Validate both splits before writing. Keep patient boundaries and message contents intact.
    for split, records in rows.items():
        write_jsonl(output_dir / f"sft_{split}.jsonl", records)
        write_jsonl(output_dir / f"sft_{split}.meta.jsonl",
                    [r for pid in splits[split] for r in metadata_by_patient[pid]])
    write_json(output_dir / "dataset_info.json", {
        f"virtual_patient_{split}": dataset_entry(f"sft_{split}.jsonl") for split in rows
    })
    split_manifest = {**provenance, "splits": splits, "excluded_patients": excluded}
    if split_reference is not None:
        split_manifest["split_reference"] = split_reference
    write_json(frozen_path, split_manifest)
    summary = {"train_rows": len(rows["train"]), "test_rows": len(rows["test"]),
               "train_patients": len(splits["train"]), "test_patients": len(splits["test"]),
               "excluded_patients": len(excluded), "split_mode": provenance["split_mode"],
               "sft_format": RESPONSE_ONLY_FORMAT, "history_pairs": SFT_HISTORY_PAIRS,
               "target_fields": ["patient_response"], "explicit_l1_input": False,
               "patient_response_source": "verbatim_diarized_patient_turns"}
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path,
                        default=ANNOTATION_ROOT / "output/transition/sequential-l1-v3")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variant", choices=("response-only",), default="response-only")
    parser.add_argument("--complete-patients-only", action="store_true",
                        help="Build a separate patient split from fully annotated patients; freeze it on first export")
    parser.add_argument("--split-from", type=Path,
                        help="Reuse a prior split_manifest.json when exporting a new SFT format")
    args = parser.parse_args()
    output_dir = args.output_dir or SFT_ROOT / "outputs/s0_response_sft_history3"
    try:
        summary = prepare_data(args.source_dir, output_dir,
                               complete_patients_only=args.complete_patients_only,
                               split_from=args.split_from, variant=args.variant)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"SFT data preparation failed: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"SFT dataset directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
