from __future__ import annotations

import json
import copy
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from annotations import Annotator, BIG_FIVE, background_task, request_structured_json
from label import label_patient
from diarize import (
    prepare_patient, progress_bar, restore_source_text, turns_from_token_boundaries,
    validate_diarization,
)
from dataset import ANNOTATION_FILES, assign_splits, load_sessions, read_jsonl, sha256_json, write_json, version_dir


def fixture_payload(fields, session_id=None, turn_id=1) -> dict:
    return {
        "labels": {
            field: {
                "value": "high",
                "rationale": "Fixture rationale for structural testing.",
            }
            for field in fields
        }
    }


class FakeResponse:
    id = "resp_test"
    model = "test-model"
    usage = None
    output_text = json.dumps({"answer": "ok"})


class FakeResponses:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return FakeResponse()


class FakeClient:
    def __init__(self):
        self.responses = FakeResponses()


class AnnotationTests(unittest.TestCase):
    def test_api_wrapper_uses_responses_structured_output_without_storage(self):
        client = FakeClient()
        payload, metadata = request_structured_json(
            client=client,
            model="test-model",
            instructions="test",
            input_text="test",
            schema_name="test_schema",
            schema={"type": "object"},
        )
        self.assertEqual(payload, {"answer": "ok"})
        self.assertEqual(metadata["response_id"], "resp_test")
        self.assertFalse(client.responses.kwargs["store"])
        self.assertEqual(
            client.responses.kwargs["text"]["format"]["type"], "json_schema"
        )
        self.assertTrue(client.responses.kwargs["text"]["format"]["strict"])

    def test_transport_retry_does_not_add_validation_feedback(self):
        client = FakeClient()
        with patch.object(client.responses, "create", side_effect=[
            ConnectionError("fixture connection failure"), FakeResponse(),
        ]) as create, patch("annotations.time.sleep"):
            request_structured_json(
                client=client, model="fixture", instructions="Original instructions.",
                input_text="Original evidence.", schema_name="fixture", schema={"type": "object"},
            )
        self.assertEqual(create.call_count, 2)
        self.assertEqual(create.call_args_list[0], create.call_args_list[1])

    def test_authentication_failure_is_not_retried_and_diagnostics_redact_keys(self):
        class AuthenticationFailure(Exception):
            status_code = 401

        client = FakeClient()
        with patch.object(client.responses, "create", side_effect=AuthenticationFailure(
            "Invalid key: sk-fixture-secret\nPlease check credentials."
        )) as create, patch("annotations.time.sleep") as sleep:
            with self.assertRaises(AuthenticationFailure) as caught:
                request_structured_json(
                    client=client, model="fixture", instructions="test", input_text="test",
                    schema_name="fixture", schema={"type": "object"},
                )
        self.assertEqual(create.call_count, 1)
        sleep.assert_not_called()
        details = caught.exception.attempt_errors
        self.assertEqual(len(details), 1)
        self.assertEqual(details[0]["status_code"], 401)
        self.assertEqual(details[0]["error_message"],
                         "Invalid key: [REDACTED] Please check credentials.")

    def test_patient_splits_do_not_overlap(self):
        splits = assign_splits(
            ["p1", "p2", "p3", "p4", "p5", "p6"],
            seed=13,
            test_patients=[],
        )
        self.assertFalse(set(splits["train"]) & set(splits["test"]))
        self.assertEqual(set(splits), {"train", "test"})
        self.assertEqual(sum(map(len, splits.values())), 6)

    def test_dataset_version_cannot_escape_output_directory(self):
        for value in ("../outside", "/tmp/outside", "nested/version"):
            with self.assertRaises(ValueError):
                version_dir(value)



class HierarchicalResponses:
    """Return schema-shaped fixture labels while recording the actual API inputs."""

    def __init__(self):
        self.calls = []
        self.fail_l2 = False
    def create(self, **kwargs):
        self.calls.append(kwargs)
        stage = kwargs["text"]["format"]["name"]
        if self.fail_l2 and stage == "l2":
            raise ConnectionError("fixture failure")
        fields = kwargs["text"]["format"]["schema"]["properties"]["labels"]["properties"]
        payload = fixture_payload(fields)
        if stage == "l3":
            payload["case_facts"] = []
        return SimpleNamespace(output_text=json.dumps(payload), status="completed",
                               id=f"resp_{len(self.calls)}", model="fixture", usage=None)


class HierarchicalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            {"turn_id": 0, "role": "therapist", "text": "How are you?"},
            {"turn_id": 1, "role": "patient", "text": "I feel very anxious about the lock."},
            {"turn_id": 2, "role": "therapist", "text": "Can you wait?"},
            {"turn_id": 3, "role": "patient", "text": "TARGET_RESPONSE_SENTINEL. I remain anxious."},
            {"turn_id": 4, "role": "therapist", "text": "What happens now?"},
            {"turn_id": 5, "role": "patient", "text": "FUTURE_SENTINEL. Still difficult."},
        ]
        self.sessions = [{"session_id": "demo_s1", "turns": self.turns},
                         {"session_id": "demo_s2", "turns": self.turns}]
        self.fake = HierarchicalResponses()
        self.runner = Annotator("fixture", workers=1, client=SimpleNamespace(responses=self.fake))

    def run_patient(self, directory, sessions=None):
        with redirect_stdout(io.StringIO()):
            label_patient("demo", sessions or self.sessions, directory, self.runner, 1)

    def test_changed_l3_source_invalidates_downstream_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.run_patient(directory)
            count = len(self.fake.calls)
            sessions = copy.deepcopy(self.sessions)
            sessions[0]["turns"][1]["text"] += " New starting fact."
            self.run_patient(directory, sessions)
            self.assertEqual(len(self.fake.calls), count * 2)

    def test_legacy_annotation_names_migrate_without_new_api_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.run_patient(directory)
            call_count = len(self.fake.calls)
            for current_name, legacy_name in ANNOTATION_FILES.values():
                (directory / current_name).replace(directory / legacy_name)

            self.run_patient(directory)

            self.assertEqual(len(self.fake.calls), call_count)
            self.assertEqual(
                {path.name for path in directory.iterdir()},
                {current_name for current_name, _ in ANNOTATION_FILES.values()},
            )

    def test_l2_failure_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch("annotations.time.sleep"):
            directory = Path(tmp)
            self.fake.fail_l2 = True
            with self.assertRaisesRegex(RuntimeError, "failed requests"):
                self.run_patient(directory)
            self.assertFalse((directory / "l2_errors.jsonl").exists())
            self.fake.fail_l2 = False
            self.run_patient(directory)
            self.assertEqual(sum(c["text"]["format"]["name"] == "l3" for c in self.fake.calls), 1)

    def test_background_uses_minimal_labels_and_plain_case_facts(self):
        task = background_task("l3", "demo", "demo_s1", self.turns[:2])
        payload = {**fixture_payload(BIG_FIVE, "demo_s1"),
                   "case_facts": ["Reports anxiety about the lock."]}
        task.validate(payload)
        self.assertEqual(
            set(task.schema["properties"]["labels"]["properties"]["openness"]["properties"]),
            {"value", "rationale"},
        )
        payload["case_facts"] = [{"text": "Legacy structured fact"}]
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            task.validate(payload)

    def test_schema_change_invalidates_cache_key(self):
        task = background_task("l3", "demo", "demo_s1", self.turns[:2])
        previous = task.cache_key("fixture")
        task.schema = copy.deepcopy(task.schema)
        task.schema["description"] = "Updated schema"
        self.assertNotEqual(previous, task.cache_key("fixture"))

    def test_session_order_comes_from_source_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "origin" / "demo_deid.json",
                       {"Transcripts": [{"session_name": "s2"}, {"session_name": "s10"}]})
            for sid in ("demo_s2", "demo_s10"):
                write_json(root / "output" / "demo" / f"{sid}_diarized.json",
                           {"patient_id": "demo", "session_id": sid, "turns": self.turns})
            with patch("dataset.ROOT", root), patch("dataset.OUT_DIR", root / "output"):
                sessions = load_sessions("demo")
            self.assertEqual([s["session_id"] for s in sessions], ["demo_s2", "demo_s10"])

    def test_diarization_failure_does_not_drop_source_words(self):
        validate_diarization({"turns": [{"role": "patient", "text": "I am anxious."}]}, "I am anxious.")
        with self.assertRaises(ValueError):
            validate_diarization({"turns": [{"role": "patient", "text": "I am calm."}]}, "I am anxious.")

    def test_diarization_progress_bar_reports_completed_work(self):
        self.assertEqual(progress_bar(0, 4, width=10), "[----------] 0/4 (0.0%)")
        self.assertEqual(progress_bar(3, 4, width=10), "[#######---] 3/4 (75.0%)")
        self.assertEqual(progress_bar(4, 4, width=10), "[##########] 4/4 (100.0%)")
        with self.assertRaisesRegex(ValueError, "bounds"):
            progress_bar(5, 4)

    def test_diarization_restores_small_copy_error_from_source(self):
        source = "What did you do? I stopped thinking. - That is helpful."
        payload = {"turns": [
            {"role": "therapist", "text": "What did you do?"},
            {"role": "patient", "text": "I just stopped thinking."},
            {"role": "therapist", "text": "That is helpful."},
        ]}

        restore_source_text(payload, source)

        self.assertEqual("".join(turn["text"] for turn in payload["turns"]), source)
        self.assertEqual(
            [turn["role"] for turn in payload["turns"]],
            ["therapist", "patient", "therapist"],
        )
        validate_diarization(payload, source)

    def test_diarization_does_not_restore_material_rewrite(self):
        payload = {"turns": [{"role": "patient", "text": "I am calm."}]}
        with self.assertRaisesRegex(ValueError, "changed or omitted"):
            restore_source_text(payload, "I am anxious and need to check the lock repeatedly.")

    def test_boundary_diarization_reconstructs_exact_source(self):
        source = "How are you? I am okay."
        payload = {"turns": [
            {"role": "therapist", "end_token": 3},
            {"role": "patient", "end_token": 6},
        ]}

        result = turns_from_token_boundaries(payload, source)

        self.assertEqual("".join(turn["text"] for turn in result["turns"]), source)
        self.assertEqual([turn["role"] for turn in result["turns"]],
                         ["therapist", "patient"])

    def test_diarization_content_filter_falls_back_to_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            source = "How are you? I am okay."
            write_json(root / "origin" / "demo_deid.json", {
                "PatientID": "demo",
                "Transcripts": [{"session_name": "s1", "segments_deid": [source]}],
            })

            class ContentFilteredThenBoundaries:
                def __init__(self):
                    self.calls = []

                def create(inner_self, **kwargs):
                    inner_self.calls.append(kwargs)
                    if len(inner_self.calls) == 1:
                        return SimpleNamespace(
                            output_text="", status="incomplete",
                            incomplete_details=SimpleNamespace(reason="content_filter"),
                        )
                    return SimpleNamespace(
                        output_text=json.dumps({"turns": [
                            {"role": "therapist", "end_token": 3},
                            {"role": "patient", "end_token": 6},
                        ]}), status="completed", id="resp_boundaries",
                        model="fixture", usage=None,
                    )

            responses = ContentFilteredThenBoundaries()
            client = SimpleNamespace(responses=responses)
            with patch("diarize.ROOT", root), patch("diarize.OUT_DIR", output), \
                    patch("diarize.build_client", return_value=client), \
                    redirect_stdout(io.StringIO()):
                prepare_patient("demo", "fixture", None)

            self.assertEqual(len(responses.calls), 2)
            self.assertEqual(
                responses.calls[1]["text"]["format"]["name"],
                "diarization_boundaries",
            )
            final = json.loads((output / "demo" / "demo_s1_diarized.json").read_text())
            self.assertEqual("".join(turn["text"] for turn in final["turns"]), source)

    def test_diarization_resumes_from_verified_segment_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            segments = ["First exact segment.", "Second exact segment."]
            write_json(root / "origin" / "demo_deid.json", {
                "PatientID": "demo",
                "Transcripts": [{"session_name": "s1", "segments_deid": segments}],
            })
            partial = output / "demo" / "demo_s1_diarized.partial.json"
            write_json(partial, {
                "patient_id": "demo", "session_id": "demo_s1",
                "turns": [{"turn_id": 0, "role": "therapist", "text": segments[0],
                           "source_segment": 0}],
                "completed_segments": 1, "source_hash": sha256_json(segments),
                "model": "fixture",
            })

            calls = []

            class ExactResponses:
                def create(self, **kwargs):
                    calls.append(kwargs)
                    payload = {"turns": [{"role": "patient", "text": segments[1]}]}
                    return SimpleNamespace(output_text=json.dumps(payload), status="completed",
                                           id="resp_resume", model="fixture", usage=None)

            client = SimpleNamespace(responses=ExactResponses())
            with patch("diarize.ROOT", root), patch("diarize.OUT_DIR", output), \
                    patch("diarize.build_client", return_value=client), redirect_stdout(io.StringIO()):
                prepare_patient("demo", "fixture", None)

            self.assertEqual(len(calls), 1)
            self.assertIn(segments[1], calls[0]["input"])
            final = json.loads((output / "demo" / "demo_s1_diarized.json").read_text())
            self.assertEqual([turn["source_segment"] for turn in final["turns"]], [0, 1])
            self.assertFalse(partial.exists())

    def test_short_session_rejected_before_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "need more"):
                self.run_patient(Path(tmp), [{"session_id": "demo_s1", "turns": self.turns[:2]}])
            self.assertEqual(self.fake.calls, [])

    def test_later_short_session_is_skipped_without_auxiliary_files(self):
        sessions = [
            {"session_id": "demo_s1", "turns": self.turns},
            {"session_id": "demo_s2", "turns": self.turns[:2]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.run_patient(directory, sessions)
            baselines = read_jsonl(directory / "l2.jsonl")
            self.assertEqual([row["session_id"] for row in baselines], ["demo_s1"])
            self.assertEqual(
                {path.name for path in directory.iterdir()},
                {"l2.jsonl", "l3.jsonl"},
            )

    def test_cli_dry_run_full_run_and_export_only_with_fake_api(self):
        from label import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pid in ("p1", "p2", "p3"):
                write_json(root / "origin" / f"{pid}_deid.json", {
                    "PatientID": pid,
                    "Transcripts": [{"session_name": "s1", "segments_deid": ["fixture"]}],
                })
                write_json(root / "output" / pid / f"{pid}_s1_diarized.json", {
                    "patient_id": pid, "session_id": f"{pid}_s1", "turns": self.turns,
                })
            with patch("label.ROOT", root), patch("dataset.ROOT", root), \
                    patch("dataset.OUT_DIR", root / "output"), patch("diarize.ROOT", root), \
                    patch("diarize.OUT_DIR", root / "output"), \
                    patch("annotations.build_client", return_value=SimpleNamespace(responses=self.fake)) as client, \
                    redirect_stdout(io.StringIO()):
                argv = ["label.py", "--dataset-version", "fixture", "--max-workers", "1",
                        "p1", "p2", "p3"]
                with patch.object(sys, "argv", argv + ["--dry-run"]):
                    main()
                client.assert_not_called()
                self.assertFalse((root / "output" / "transition").exists())
                with patch.object(sys, "argv", argv):
                    main()
                base = root / "output" / "transition" / "fixture"
                self.assertEqual(
                    {path.name for path in (base / "sft").iterdir()},
                    {"sft_train.jsonl", "sft_test.jsonl", "sft_train.meta.jsonl", "sft_test.meta.jsonl",
                     "dataset_info.json", "split_manifest.json", "summary.json"},
                )
                self.assertEqual(len(read_jsonl(base / "sft" / "sft_train.jsonl")), 4)
                self.assertEqual(len(read_jsonl(base / "sft" / "sft_test.jsonl")), 2)
                for patient_dir in (base / "patients").iterdir():
                    self.assertEqual(
                        {path.name for path in patient_dir.iterdir()},
                        {"l2.jsonl", "l3.jsonl"},
                    )
                client.reset_mock()
                with patch.object(sys, "argv", ["label.py", "--dataset-version", "fixture", "--export-only"]):
                    main()
                client.assert_not_called()

if __name__ == "__main__":
    unittest.main()
