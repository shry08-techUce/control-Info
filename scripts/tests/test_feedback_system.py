import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.dataset_manager import DatasetManager
from scripts.feedback_manager import (
    FeedbackStorageError,
    FeedbackStore,
    FeedbackValidationError,
)
from scripts.label_taxonomy import CORE_SUPPORTED_LABELS
from scripts.predict_model import PredictionService


def write_registry(path, extension=None):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("label_id", "label_name", "description", "status"),
            lineterminator="\n",
        )
        writer.writeheader()
        rows = [
            {
                "label_id": index,
                "label_name": label,
                "description": f"Core label {label}",
                "status": "active",
            }
            for index, label in enumerate(CORE_SUPPORTED_LABELS, start=1)
        ]
        if extension:
            rows.append(
                {
                    "label_id": len(rows) + 1,
                    "label_name": extension,
                    "description": f"Extension label {extension}",
                    "status": "active",
                }
            )
        writer.writerows(rows)


def write_dataset(path):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("token", "context", "label", "source"))
        writer.writerow(("open", "open calculator", "Action", "manual"))
        writer.writerow(("calculator", "open calculator", "Application", "manual"))


class FeedbackSystemTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.dataset_dir = self.root / "dataset"
        self.feedback_dir = self.dataset_dir / "feedback"
        self.dataset_dir.mkdir()
        self.labels_path = self.dataset_dir / "labels.csv"
        self.dataset_path = self.dataset_dir / "og_token_dataset.csv"
        write_registry(self.labels_path)
        write_dataset(self.dataset_path)
        self.store = FeedbackStore(
            self.feedback_dir,
            label_path=self.labels_path,
            training_dataset_path=self.dataset_path,
        )

    def submit(self, **overrides):
        data = {
            "token": "Chrome",
            "context": "launch the browser",
            "predicted_label": "Browser",
            "corrected_label": "Application",
            "confidence": 0.72,
            "model_version": 7,
            "is_correct": False,
        }
        data.update(overrides)
        return self.store.submit(**data)

    def test_submission_preserves_prediction_and_correction(self):
        result = self.submit(corrected_token="Chrome Stable")
        record = result["record"]

        self.assertFalse(result["duplicate"])
        self.assertEqual(record["feedback_status"], "pending")
        self.assertEqual(record["predicted_label"], "Browser")
        self.assertEqual(record["corrected_label"], "Application")
        self.assertEqual(record["corrected_token"], "Chrome Stable")
        self.assertEqual(record["model_version"], 7)
        self.assertEqual(len(record["feedback_id"]), 35)
        self.assertTrue(self.store.pending_path.is_file())

    def test_correct_prediction_confirmation_uses_predicted_label(self):
        result = self.submit(
            token="open",
            context="open the calculator",
            predicted_label="Action",
            corrected_label=None,
            is_correct=True,
        )

        self.assertTrue(result["record"]["is_correct"])
        self.assertEqual(result["record"]["corrected_label"], "Action")

    def test_invalid_feedback_fields_are_rejected(self):
        for invalid in (
            {"token": "  "},
            {"confidence": float("nan")},
            {"confidence": 1.1},
            {"model_version": True},
            {"is_correct": "yes"},
            {"predicted_label": "Unregistered"},
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(FeedbackValidationError):
                    self.submit(**invalid)

    def test_exact_duplicates_are_not_appended_and_conflicts_are_flagged(self):
        first = self.submit(feedback_id="feedback-one")
        duplicate = self.submit(feedback_id="feedback-two")
        self.assertFalse(first["duplicate"])
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(duplicate["record"]["feedback_id"], "feedback-one")

        conflict = self.submit(
            feedback_id="feedback-conflict",
            corrected_label="Browser",
        )
        self.assertTrue(conflict["conflict"])
        self.assertTrue(conflict["record"]["conflict"])
        self.assertIn(
            "feedback-conflict",
            self.store._latest_records()[0]["feedback-one"]["conflict_with"],
        )

    def test_review_requires_explanation_to_resolve_conflicts_and_is_audited(self):
        self.submit(feedback_id="feedback-one")
        self.submit(
            feedback_id="feedback-conflict",
            corrected_label="Browser",
        )
        with self.assertRaisesRegex(FeedbackValidationError, "requires an explanation"):
            self.store.review_feedback(
                "feedback-conflict",
                decision="approve",
                reviewer="reviewer@example",
            )

        approved = self.store.review_feedback(
            "feedback-conflict",
            decision="approve",
            reviewer="reviewer@example",
            explanation="Reviewed the application context and selected Browser.",
        )
        self.assertEqual(approved["feedback_status"], "approved")
        self.assertTrue(approved["conflict_resolved"])
        self.assertTrue(approved["training_eligible"])
        self.assertTrue(self.store.review_events_path.is_file())
        self.assertEqual(len(self.store.approved_training_examples()), 1)

    def test_rejected_feedback_is_retained_but_not_training_eligible(self):
        record = self.submit()["record"]
        rejected = self.store.review_feedback(
            record["feedback_id"],
            decision="reject",
            reviewer="reviewer@example",
            explanation="The correction was not supported by context.",
        )

        self.assertEqual(rejected["feedback_status"], "rejected")
        self.assertFalse(rejected["training_eligible"])
        self.assertEqual(self.store.approved_training_examples(), [])
        self.assertEqual(self.store.summary()["rejected_feedback"], 1)

    def test_unsupported_label_requires_review_before_registry_registration(self):
        submitted = self.submit(
            corrected_label="SearchEngine",
            label_definition="A software system for finding information on the web.",
        )
        record = submitted["record"]
        self.assertEqual(record["feedback_status"], "unsupported_label")
        self.assertFalse(record["training_eligible"])
        self.assertNotIn("SearchEngine", self.labels_path.read_text(encoding="utf-8"))

        with self.assertRaisesRegex(FeedbackValidationError, "unsupported"):
            self.store.review_feedback(
                record["feedback_id"],
                decision="approve",
                reviewer="reviewer@example",
            )
        proposal = self.store.review_label_proposal(
            record["feedback_id"],
            decision="approve",
            reviewer="reviewer@example",
            definition="A software system for finding information on the web.",
        )
        self.assertEqual(proposal["proposal_status"], "approved")
        self.assertTrue(
            any((self.feedback_dir / "label_registry_backups").iterdir())
        )

        approved = self.store.review_feedback(
            record["feedback_id"],
            decision="approve",
            reviewer="reviewer@example",
        )
        self.assertEqual(approved["corrected_label"], "SearchEngine")
        self.assertTrue(approved["training_eligible"])

    def test_corrupt_feedback_is_reported_and_blocks_dataset_use(self):
        self.store.pending_path.parent.mkdir(parents=True, exist_ok=True)
        self.store.pending_path.write_text("{broken json\n", encoding="utf-8")

        summary = self.store.summary()
        self.assertEqual(len(summary["corrupted_records"]), 1)
        with self.assertRaises(FeedbackStorageError):
            self.store.approved_training_examples()

    def test_python_json_request_stores_feedback_and_checks_model_version(self):
        service = PredictionService(
            model_choice="candidate",
            feedback_store=self.store,
        )
        response = service.handle_request(
            {
                "action": "submit_feedback",
                "request_id": "rust-feedback-1",
                "token": "Chrome",
                "context": "launch the browser",
                "predicted_label": "Browser",
                "corrected_label": "Application",
                "confidence": 0.72,
                "model_version": service.model_version,
                "is_correct": False,
            }
        )
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["feedback_status"], "pending")
        self.assertFalse(response["training_eligible"])

        stale = service.handle_request(
            {
                "action": "submit_feedback",
                "request_id": "rust-feedback-stale",
                "token": "Chrome",
                "context": "launch the browser",
                "predicted_label": "Browser",
                "corrected_label": "Application",
                "confidence": 0.72,
                "model_version": 999,
                "is_correct": False,
            }
        )
        self.assertEqual(stale["status"], "error")
        self.assertEqual(stale["error"]["code"], "model_version_mismatch")

    def test_approved_feedback_creates_immutable_version_without_touching_source(self):
        original_bytes = self.dataset_path.read_bytes()
        feedback = self.submit(
            token="Notepad",
            context="open notepad",
            predicted_label="Application",
            corrected_label="Application",
            is_correct=True,
        )["record"]
        approved = self.store.review_feedback(
            feedback["feedback_id"],
            decision="approve",
            reviewer="reviewer@example",
        )
        self.assertTrue(approved["training_eligible"])
        manager = DatasetManager(
            self.root,
            feedback_store=self.store,
        )

        report = manager.create_next_version()
        latest = manager.latest_version()
        self.assertEqual(report["status"], "created")
        self.assertEqual(report["dataset_version"], "v001")
        self.assertEqual(self.dataset_path.read_bytes(), original_bytes)
        self.assertEqual(latest["metadata"]["feedback_ids"], [feedback["feedback_id"]])
        self.assertTrue(latest["metadata"]["dataset_sha256"])
        self.assertEqual(len(list((self.dataset_dir / "versions").glob("v*"))), 2)

        unchanged = manager.create_next_version()
        self.assertEqual(unchanged["status"], "no_changes")
        self.assertEqual(manager.latest_version()["metadata"]["dataset_version"], "v001")

    def test_dataset_rollback_publishes_new_version_and_preserves_history(self):
        manager = DatasetManager(self.root, feedback_store=self.store)
        manager.create_next_version()
        feedback = self.submit(
            token="Paint",
            context="open paint",
            predicted_label="Application",
            corrected_label="Application",
            is_correct=True,
        )["record"]
        self.store.review_feedback(
            feedback["feedback_id"],
            decision="approve",
            reviewer="reviewer@example",
        )
        manager.create_next_version()

        report = manager.rollback_to_version(
            "v000",
            reviewer="reviewer@example",
            reason="Revert the last dataset update.",
        )
        self.assertEqual(report["dataset_version"], "v002")
        self.assertEqual(report["rollback_of"], "v000")
        self.assertEqual(manager.latest_version()["metadata"]["source"], "reviewed_rollback")

    def test_feedback_summary_is_written_as_real_status_counts(self):
        self.submit(feedback_id="feedback-one")
        self.store.review_feedback(
            "feedback-one",
            decision="reject",
            reviewer="reviewer@example",
            explanation="Rejected for this test.",
        )
        path = self.root / "reports" / "feedback_summary.json"

        report = self.store.write_summary(path)

        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)
        self.assertEqual(report["total_feedback_records"], 1)
        self.assertEqual(report["incorrect_predictions"], 1)
        self.assertEqual(report["rejected_feedback"], 1)


if __name__ == "__main__":
    unittest.main()
