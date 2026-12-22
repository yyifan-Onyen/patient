#!/usr/bin/env python3
"""Prepare patient and session backgrounds and export spoken replies."""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from annotations import Annotator, background_task
from dataset import (
    ROOT, DEFAULT_MODEL, SCHEMA_VERSION, GUIDELINE_VERSION, safe_id, version_dir,
    load_json, write_json, load_sessions, build_interactions,
    assign_splits, annotation_path,
)
from diarize import prepare_patient, progress_bar

sys.path.insert(0, str(ROOT))
from prepare_sft_data import prepare_data


@contextmanager
def patient_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    original = sys.stdout
    with path.open("a", encoding="utf-8") as handle:
        class Tee:
            def write(self, text):
                original.write(text)
                handle.write(text)
                return len(text)

            def flush(self):
                original.flush()
                handle.flush()

        sys.stdout = Tee()
        try:
            yield
        finally:
            sys.stdout = original


def starting_prefix(session: dict, count: int) -> list[dict]:
    interactions, _ = build_interactions(session["turns"])
    if len(interactions) <= count:
        raise ValueError(f"{session['session_id']}: need more than {count} interactions")
    return interactions[count]["history_before"]


def label_patient(patient_id: str, sessions: list[dict], directory: Path,
                  annotator: Annotator, start_pairs: int) -> None:
    # Validate all start boundaries before spending requests on this patient. A later
    # session with no post-prefix exchange cannot yield a transition, so skip it rather
    # than discarding the patient's other usable sessions.
    prefixes, eligible_sessions = {}, []
    for index, session in enumerate(sessions):
        sid = session["session_id"]
        try:
            prefixes[sid] = starting_prefix(session, start_pairs)
        except ValueError:
            if index == 0:
                raise
            print(f"skip: {sid} has no interaction after the {start_pairs}-interaction prefix",
                  flush=True)
            continue
        eligible_sessions.append(session)
    first = sessions[0]["session_id"]
    l3_task = background_task("l3", patient_id, first, prefixes[first])
    l3 = annotator.run("l3", [l3_task], annotation_path(directory, "l3", migrate=True))[patient_id]
    l2_tasks = [background_task("l2", patient_id, s["session_id"], prefixes[s["session_id"]], l3)
                for s in eligible_sessions]
    annotator.run("l2", l2_tasks, annotation_path(directory, "l2", migrate=True))


def make_manifest(args, patients: list[str], sessions: dict) -> dict:
    splits = assign_splits(patients, seed=args.seed, test_patients=args.test_patient)
    calibration = sorted(set(args.calibration_patient or splits["train"][:3]))
    if set(calibration) - set(splits["train"]):
        raise ValueError("calibration patients must belong to train")
    return {
        "dataset_version": args.dataset_version, "schema_version": SCHEMA_VERSION,
        "guideline_version": GUIDELINE_VERSION, "seed": args.seed,
        "splits": splits, "calibration_patients": calibration,
        "start_rule": {"skip_complete_interactions": args.start_after_interactions,
                       "l3": "first_session_start_prefix", "l2": "current_session_start_prefix"},
        "limits": {"max_sessions": args.max_sessions,
                   "max_transitions_per_session": args.max_transitions_per_session},
        "annotation": {"model": args.model, "api": "responses", "store": False,
                       "order": ["l3", "l2"]},
        "sources": {pid: [{"session_id": s["session_id"], "sha256": s["source_hash"]}
                         for s in sessions[pid]] for pid in patients},
    }


def freeze_manifest(path: Path, manifest: dict, force: bool) -> None:
    if path.exists() and not force:
        previous = load_json(path)
        previous.pop("created_at", None)
        if previous != manifest:
            raise ValueError("Frozen settings or sources changed; choose a new dataset version or --force")
        print("[resume] manifest unchanged", flush=True)
    else:
        write_json(path, {**manifest, "created_at": datetime.now(timezone.utc).isoformat()})


def optional_int(name: str) -> int | None:
    value = os.getenv(name)
    return int(value) if value else None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patient_ids", nargs="*")
    parser.add_argument("--dataset-version", default=os.getenv("DATASET_VERSION", "starting-background-v1"))
    parser.add_argument("--model", default=os.getenv("MODEL", DEFAULT_MODEL))
    parser.add_argument("--seed", type=int, default=int(os.getenv("SEED", "13")))
    parser.add_argument("--test-patient", action="append", default=os.getenv("TEST_PATIENTS", "").split())
    parser.add_argument("--calibration-patient", action="append",
                        default=os.getenv("CALIBRATION_PATIENTS", "").split())
    parser.add_argument("--start-after-interactions", type=int,
                        default=int(os.getenv("START_PREFIX_PAIRS", "1")))
    parser.add_argument("--max-sessions", type=int, default=optional_int("MAX_SESSIONS"))
    parser.add_argument("--max-transitions-per-session", type=int, default=optional_int("MAX_TRANSITIONS_PER_SESSION"))
    parser.add_argument("--max-workers", type=int, default=int(os.getenv("MAX_CONCURRENCY", "2")))
    parser.add_argument("--force", action="store_true", default=os.getenv("FORCE") == "1",
                        help="Reannotate all layers; reuse existing diarization")
    parser.add_argument("--rediarize", action="store_true", help="Explicitly redo speaker diarization")
    parser.add_argument("--export-only", action="store_true", help="Export cached annotations without API calls")
    parser.add_argument("--dry-run", action="store_true", help="Validate local inputs and print scope, no API or writes")
    args = parser.parse_args()
    if args.dry_run and args.export_only:
        parser.error("--dry-run and --export-only cannot be combined")
    if args.export_only and (args.patient_ids or args.rediarize):
        parser.error("--export-only uses the frozen manifest; do not supply patients or --rediarize")
    if args.start_after_interactions < 1 or args.max_workers < 1:
        parser.error("start-after-interactions and max-workers must be positive")
    for name in ("max_sessions", "max_transitions_per_session"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")
    safe_id(args.dataset_version)
    for pid in args.patient_ids:
        safe_id(pid)
    return args


def main():
    args = parse_args()
    if args.export_only:
        base = ROOT / "output" / "transition" / args.dataset_version
        prepare_data(base, base / "sft")
        return
    patients = sorted(set(args.patient_ids or [p.name.removesuffix("_deid.json")
                                             for p in (ROOT / "origin").glob("*_deid.json")]))
    assign_splits(patients, seed=args.seed, test_patients=args.test_patient)
    # Read-only preflight covers every patient before the first possible API call.
    for pid in patients:
        raw = load_json(ROOT / "origin" / f"{safe_id(pid)}_deid.json")
        if raw.get("PatientID", pid) != pid or not raw.get("Transcripts"):
            raise ValueError(f"{pid}: invalid source identity or empty transcripts")
    print(f"Model: {args.model}\nPatients: {', '.join(patients)}\nDataset: {args.dataset_version}", flush=True)
    print("Order: diarize -> patient profile -> session baseline -> patient replies", flush=True)
    if args.dry_run:
        for pid in patients:
            prepare_patient(pid, args.model, args.max_sessions, force=args.rediarize, dry_run=True)
        print("Dry run complete; no API requests or output changes.")
        return
    base = version_dir(args.dataset_version)
    sessions = {}
    for i, pid in enumerate(patients, 1):
        with patient_log(base / "logs" / f"{pid}.log"):
            print(f"Diarization {progress_bar(i - 1, len(patients))} "
                  f"patient {i}/{len(patients)}: {pid}", flush=True)
            prepare_patient(pid, args.model, args.max_sessions, force=args.rediarize)
            sessions[pid] = load_sessions(pid, args.max_sessions)
            for session_index, session in enumerate(sessions[pid]):
                try:
                    starting_prefix(session, args.start_after_interactions)
                except ValueError:
                    if session_index == 0:
                        raise
                    continue
    print(f"Diarization {progress_bar(len(patients), len(patients))} complete", flush=True)
    manifest = make_manifest(args, patients, sessions)
    freeze_manifest(base / "manifest.json", manifest, args.force)
    annotator = Annotator(args.model, args.max_workers, args.force)
    for i, pid in enumerate(patients, 1):
        with patient_log(base / "logs" / f"{pid}.log"):
            print(f"Labeling [{i}/{len(patients)}] {pid}", flush=True)
            label_patient(pid, sessions[pid], base / "patients" / pid, annotator,
                          args.start_after_interactions)
    prepare_data(base, base / "sft")


if __name__ == "__main__":
    main()
