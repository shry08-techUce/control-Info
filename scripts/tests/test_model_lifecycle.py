import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.dataset_manager import DatasetManager
from scripts.feedback_manager import FeedbackStore
from scripts.label_taxonomy import CORE_SUPPORTED_LABELS
from scripts.model_lifecycle import (
    ModelLifecycleError,
    deploy_candidate,
    retrain_candidate,
    rollback_model,
    _validated_evaluation,
)
from scripts.predict_model import load_model
from scripts.train_model import train_model


def write_registry(path):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("label_id", "label_name", "description", "status"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(
            {
                "label_id": index,
                "label_name": label,
                "description": f"Test label {label}",
                "status": "active",
            }
            for index, label in enumerate(CORE_SUPPORTED_LABELS, start=1)
        )


def write_dataset(path):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("token", "context", "label", "source"))
        writer.writerow(("open", "open calculator", "Action", "fixture"))
        writer.writerow(("calculator", "open calculator", "Application", "fixture"))


class ModelLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        dataset_dir = self.root / "dataset"
        dataset_dir.mkdir()
        write_registry(dataset_dir / "labels.csv")
        write_dataset(dataset_dir / "og_token_dataset.csv")
        self.feedback_store = FeedbackStore(
            dataset_dir / "feedback",
            label_path=dataset_dir / "labels.csv",
            training_dataset_path=dataset_dir / "og_token_dataset.csv",
        )
        self.dataset_manager = DatasetManager(
            self.root,
            feedback_store=self.feedback_store,
        )
        self.models_dir = self.root / "models"
        self.reports_dir = self.root / "reports"

    def _approve_training_feedback(self, count=5):
        for index in range(count):
            feedback_id = f"lifecycle-feedback-{index}"
            self.feedback_store.submit(
                feedback_id=feedback_id,
                token=f"application-{index}",
                context=f"open application number {index}",
                predicted_label="Application",
                corrected_label="Application",
                confidence=0.7,
                model_version=1,
                is_correct=True,
            )
            self.feedback_store.review_feedback(
                feedback_id,
                decision="approve",
                reviewer="lifecycle-test",
            )

    def _train_candidate(self):
        self.dataset_manager.create_next_version()
        self._approve_training_feedback()
        result = retrain_candidate(
            minimum_approved_examples=5,
            dataset_manager=self.dataset_manager,
            model_dir=self.models_dir,
            report_path=self.reports_dir / "retraining_report.json",
        )
        self.assertEqual(result["status"], "evaluated", result)
        self.assertEqual(result["training_trigger"]["approved_examples_since_training"], 5)
        return result

    def test_retraining_requires_dataset_changes(self):
        result = retrain_candidate(
            dataset_manager=self.dataset_manager,
            model_dir=self.models_dir,
            report_path=self.reports_dir / "retraining_report.json",
        )

        self.assertEqual(result["status"], "dataset_unchanged")
        self.assertFalse((self.models_dir / "model_metadata.json").exists())
        self.assertFalse((self.models_dir / "versions").exists())

    def test_retraining_writes_candidate_and_does_not_promote_it(self):
        result = self._train_candidate()
        candidate_path = Path(result["candidate"]["metadata"])
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))

        self.assertEqual(candidate["release_channel"], "candidate")
        self.assertFalse(candidate["approved"])
        self.assertEqual(candidate["deployment_status"], "not_deployed")
        self.assertTrue(Path(result["candidate"]["artifact"]).is_file())
        self.assertFalse((self.models_dir / "model_metadata.json").exists())
        self.assertEqual(result["evaluation"]["status"], "not_accepted")

    def test_deployment_rejects_unaccepted_evaluation_without_changing_active_model(self):
        result = self._train_candidate()
        candidate_path = Path(result["candidate"]["metadata"])
        evaluation_path = self.reports_dir / "evaluation_summary.json"
        lifecycle_constants = {
            "MODEL_DIR": self.models_dir,
            "VERSIONS_DIR": self.models_dir / "versions",
            "APPROVED_METADATA": self.models_dir / "model_metadata.json",
            "CANDIDATE_METADATA": self.models_dir / "candidate_model_metadata.json",
            "REPORT_DIR": self.reports_dir,
            "DEPLOYMENT_HISTORY": self.reports_dir / "deployment_history.json",
        }

        with patch.multiple("scripts.model_lifecycle", **lifecycle_constants):
            with self.assertRaisesRegex(
                ModelLifecycleError,
                "passed every configured evaluation acceptance gate",
            ):
                deploy_candidate(
                    candidate_path,
                    evaluation_path,
                    reviewer="lifecycle-test",
                    reason="Acceptance rejection test.",
                )

        self.assertFalse((self.models_dir / "model_metadata.json").exists())
        history = json.loads(
            (self.reports_dir / "deployment_history.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(history[-1]["status"], "failed")
        self.assertEqual(history[-1]["event"], "deploy")

    def test_deployment_rejects_candidate_metadata_outside_version_store(self):
        result = self._train_candidate()
        outside_path = self.root / "outside-candidate.json"
        outside_path.write_text("{}", encoding="utf-8")
        lifecycle_constants = {
            "MODEL_DIR": self.models_dir,
            "VERSIONS_DIR": self.models_dir / "versions",
            "APPROVED_METADATA": self.models_dir / "model_metadata.json",
            "CANDIDATE_METADATA": self.models_dir / "candidate_model_metadata.json",
            "REPORT_DIR": self.reports_dir,
            "DEPLOYMENT_HISTORY": self.reports_dir / "deployment_history.json",
        }

        with patch.multiple("scripts.model_lifecycle", **lifecycle_constants):
            with self.assertRaisesRegex(
                ModelLifecycleError,
                "must be stored under models/versions",
            ):
                deploy_candidate(
                    outside_path,
                    Path(result["evaluation"]["summary"]),
                    reviewer="lifecycle-test",
                    reason="Reject untrusted model metadata path.",
                )

        self.assertFalse((self.models_dir / "model_metadata.json").exists())

    def test_deployment_restores_active_reference_and_cleans_failed_stage(self):
        result = self._train_candidate()
        candidate_path = Path(result["candidate"]["metadata"])
        evaluation_path = self.reports_dir / "evaluation_summary.json"
        lifecycle_constants = {
            "MODEL_DIR": self.models_dir,
            "VERSIONS_DIR": self.models_dir / "versions",
            "APPROVED_METADATA": self.models_dir / "model_metadata.json",
            "CANDIDATE_METADATA": self.models_dir / "candidate_model_metadata.json",
            "REPORT_DIR": self.reports_dir,
            "DEPLOYMENT_HISTORY": self.reports_dir / "deployment_history.json",
            "ROOT": self.root,
        }
        original_load_model = load_model

        def fail_active_reference(model_choice="approved", metadata_path=None):
            if model_choice == "approved" and metadata_path is None:
                raise ValueError("simulated active-reference verification failure")
            return original_load_model(model_choice, metadata_path)

        with (
            patch.multiple("scripts.model_lifecycle", **lifecycle_constants),
            patch("scripts.predict_model.ROOT", self.root),
            patch("scripts.predict_model.MODEL_DIR", self.models_dir),
            patch(
                "scripts.model_lifecycle.load_model",
                side_effect=fail_active_reference,
            ),
            patch(
                "scripts.model_lifecycle._validated_evaluation",
                return_value={
                    "evaluation": {
                        "candidate": {"metrics": {"accuracy": 0.5}}
                    }
                },
            ),
        ):
            with self.assertRaisesRegex(
                ModelLifecycleError,
                "Active model reference failed verification and was restored",
            ):
                deploy_candidate(
                    candidate_path,
                    evaluation_path,
                    reviewer="lifecycle-test",
                    reason="Active reference recovery test.",
                )

        version_dir = candidate_path.parent
        self.assertFalse((self.models_dir / "model_metadata.json").exists())
        self.assertFalse((version_dir / "approved_model.joblib").exists())
        self.assertFalse((version_dir / "approved_metadata.json").exists())
        self.assertTrue((version_dir / "candidate_model.joblib").is_file())

    def test_evaluation_must_match_candidate_artifact_and_dataset_hashes(self):
        candidate_metadata = {
            "model_version": 3,
            "artifact_sha256": "candidate-artifact-hash",
            "dataset_version_sha256": "training-dataset-hash",
        }
        summary = {
            "acceptance": {
                "status": "eligible_for_manual_review",
                "automatic_deployment": False,
                "failed_gates": [],
            },
            "comparison": {"status": "evaluated"},
            "models": {
                "candidate": {
                    "status": "loaded",
                    "model_version": 3,
                    "artifact_sha256": "candidate-artifact-hash",
                    "integrity_status": "sha256_verified",
                    "data_independence": {"status": "verified"},
                }
            },
            "dataset": {"sha256": "training-dataset-hash"},
            "evaluation": {
                "candidate": {
                    "status": "evaluated",
                    "metrics": {"accuracy": 0.75},
                }
            },
        }
        evaluation_path = self.root / "evaluation.json"
        evaluation_path.write_text(json.dumps(summary), encoding="utf-8")

        self.assertEqual(
            _validated_evaluation(candidate_metadata, evaluation_path),
            summary,
        )

        summary["dataset"]["sha256"] = "different-dataset-hash"
        evaluation_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(ModelLifecycleError, "does not verify"):
            _validated_evaluation(candidate_metadata, evaluation_path)

    def test_rollback_restores_previous_approved_model_reference(self):
        dataset_path = self.root / "dataset" / "og_token_dataset.csv"
        labels_path = self.root / "dataset" / "labels.csv"
        versions_dir = self.models_dir / "versions"
        versions_dir.mkdir(parents=True)

        for version in (1, 2):
            version_dir = versions_dir / f"v{version:03d}"
            version_dir.mkdir()
            metadata = train_model(
                dataset_path=dataset_path,
                label_path=labels_path,
                model_path=version_dir / "approved_model.joblib",
                metadata_path=version_dir / "approved_metadata.json",
                model_version=version,
                dataset_version="v000",
            )
            metadata.update(
                {
                    "model_file": (
                        f"models/versions/v{version:03d}/approved_model.joblib"
                    ),
                    "release_channel": "approved",
                    "approved": True,
                }
            )
            (version_dir / "approved_metadata.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )

        active_metadata = json.loads(
            (versions_dir / "v002" / "approved_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        self.models_dir.mkdir(parents=True, exist_ok=True)
        active_path = self.models_dir / "model_metadata.json"
        active_path.write_text(json.dumps(active_metadata), encoding="utf-8")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        with (
            patch("scripts.model_lifecycle.MODEL_DIR", self.models_dir),
            patch("scripts.model_lifecycle.VERSIONS_DIR", versions_dir),
            patch("scripts.model_lifecycle.APPROVED_METADATA", active_path),
            patch(
                "scripts.model_lifecycle.DEPLOYMENT_HISTORY",
                self.reports_dir / "deployment_history.json",
            ),
            patch("scripts.model_lifecycle.REPORT_DIR", self.reports_dir),
            patch("scripts.model_lifecycle.ROOT", self.root),
            patch("scripts.predict_model.ROOT", self.root),
            patch("scripts.predict_model.MODEL_DIR", self.models_dir),
            patch("scripts.predict_model.APPROVED_METADATA_FILE", active_path),
        ):
            event = rollback_model(
                version=1,
                reviewer="lifecycle-test",
                reason="Restore prior approved fixture.",
            )
            restored_model, restored_metadata = load_model("approved")

        self.assertEqual(event["status"], "rolled_back")
        self.assertEqual(event["from_model_version"], 2)
        self.assertEqual(event["model_version"], 1)
        self.assertEqual(restored_metadata["model_version"], 1)
        self.assertEqual(set(restored_model.classes_), {"Action", "Application"})
        self.assertTrue((versions_dir / "v002" / "approved_model.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
