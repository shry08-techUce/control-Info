import csv
import tempfile
import unittest
from pathlib import Path

from scripts.dataset_validation import validate_dataset
from scripts.evaluation_core import (
    check_model_data_independence,
    create_splits,
    evaluate_predictions,
    evaluate_unknown_rows,
)
from scripts.evaluate_model import load_criteria, run_evaluation
from scripts.label_taxonomy import SUPPORTED_LABELS
from scripts.train_model import train_model


class FixedProbabilityModel:
    classes_ = ["Action", "Browser"]

    def predict_proba(self, documents):
        return [[0.8, 0.2] if "open" in documents[0] else [0.3, 0.7]]


def write_registry(path):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("label_id", "label_name", "description", "status"),
        )
        writer.writeheader()
        for label_id, label in enumerate(SUPPORTED_LABELS, start=1):
            writer.writerow(
                {
                    "label_id": label_id,
                    "label_name": label,
                    "description": label,
                    "status": "active",
                }
            )


def grouped_examples():
    rows = []
    for label, token_prefix in (("Action", "open"), ("Browser", "chrome")):
        for index in range(5):
            rows.append(
                {
                    "token": f"{token_prefix}{index}",
                    "context": f"unique command context {label} {index}",
                    "label": label,
                    "source": "unit-test-fixture",
                }
            )
    return rows


class ModelEvaluationTests(unittest.TestCase):
    def test_group_stratified_splits_are_reproducible_and_disjoint(self):
        rows = grouped_examples()
        first, first_info = create_splits(rows, random_state=19)
        second, second_info = create_splits(rows, random_state=19)
        self.assertEqual(first_info["status"], "ready")
        self.assertEqual(second_info["status"], "ready")
        self.assertEqual(
            {
                name: [row["token"] for row in split]
                for name, split in first.items()
            },
            {
                name: [row["token"] for row in split]
                for name, split in second.items()
            },
        )
        self.assertEqual(
            sum(len(split) for split in first.values()),
            len(rows),
        )
        self.assertEqual(set(first), {"train", "validation", "test"})
        all_tokens = [
            row["token"]
            for split in first.values()
            for row in split
        ]
        self.assertEqual(len(all_tokens), len(set(all_tokens)))

    def test_small_real_dataset_reports_stratification_impossible(self):
        root = Path(__file__).resolve().parents[2]
        validation = validate_dataset(
            root / "dataset" / "og_token_dataset.csv",
            root / "dataset" / "labels.csv",
        )
        splits, info = create_splits(validation.rows)
        self.assertIsNone(splits)
        self.assertEqual(info["status"], "blocked")
        self.assertIn("Insufficient labels", info["reasons"][1])

    def test_metrics_include_multiclass_per_label_and_threshold_results(self):
        truth = ["Action", "Action", "Browser", "Browser"]
        records = [
            {"predicted_label": "Action", "confidence": 0.9, "probabilities": {
                "Action": 0.9, "Browser": 0.1
            }},
            {"predicted_label": "Browser", "confidence": 0.8, "probabilities": {
                "Action": 0.2, "Browser": 0.8
            }},
            {"predicted_label": "Action", "confidence": 0.4, "probabilities": {
                "Action": 0.4, "Browser": 0.6
            }},
            {"predicted_label": "Browser", "confidence": 0.3, "probabilities": {
                "Action": 0.3, "Browser": 0.7
            }},
        ]
        metrics, matrix, predictions = evaluate_predictions(
            truth,
            records,
            threshold=0.5,
            thresholds=(0.5, 0.85),
        )
        self.assertEqual(metrics["accuracy"], 0.25)
        self.assertEqual(metrics["per_label"]["Action"]["support"], 2)
        self.assertEqual(metrics["per_label"]["Browser"]["support"], 2)
        self.assertAlmostEqual(
            metrics["confidence"]["multiclass_brier_score"],
            0.45,
        )
        self.assertAlmostEqual(
            metrics["confidence"]["expected_calibration_error_10_bins"],
            0.5,
        )
        self.assertEqual(metrics["confidence"]["threshold_curve"][0]["coverage"], 0.5)
        self.assertEqual(metrics["confidence"]["threshold_curve"][1]["coverage"], 0.25)
        self.assertEqual(predictions, ["Action", "Browser", "Unknown", "Unknown"])
        self.assertEqual(sum(sum(row) for row in matrix), 4)

    def test_explicit_splits_reject_shared_contexts(self):
        rows = [
            {
                "token": "open",
                "context": "open the browser",
                "label": "Action",
                "source": "test",
                "split": "train",
            },
            {
                "token": "browser",
                "context": "open the browser",
                "label": "Browser",
                "source": "test",
                "split": "test",
            },
        ]
        splits, info = create_splits(rows)
        self.assertIsNotNone(splits)
        self.assertEqual(info["status"], "blocked")
        self.assertEqual(info["cross_split_group_conflicts"], 1)

    def test_unknown_rejection_reports_per_category_and_threshold_curve(self):
        metadata = {"preprocessing_version": 2}
        rows = [
            {
                "token": "unregistered",
                "context": "open unregistered",
                "category": "unsupported_word",
            }
        ]
        report = evaluate_unknown_rows(
            FixedProbabilityModel(),
            metadata,
            rows,
            threshold=0.9,
            thresholds=(0.5, 0.9),
        )
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["rejection_rate"], 1.0)
        self.assertEqual(
            report["by_category"]["unsupported_word"]["examples"],
            1,
        )
        self.assertEqual(report["threshold_curve"][0]["rejection_rate"], 0.0)
        self.assertEqual(report["threshold_curve"][1]["rejection_rate"], 1.0)

    def test_acceptance_criteria_are_configurable_and_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            criteria_path = Path(temp) / "criteria.json"
            criteria_path.write_text(
                '{"minimum_accuracy": 0.9, "confidence_thresholds": [0.4, 0.8]}',
                encoding="utf-8",
            )
            criteria = load_criteria(criteria_path)
            self.assertEqual(criteria["minimum_accuracy"], 0.9)
            self.assertEqual(criteria["confidence_thresholds"], [0.4, 0.8])
            criteria_path.write_text('{"minimum_accuracy": 1.1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                load_criteria(criteria_path)

    def test_training_uses_train_split_only_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset_path = root / "dataset.csv"
            labels_path = root / "labels.csv"
            write_registry(labels_path)
            rows = [
                ("open", "open app", "Action", "train"),
                ("chrome", "launch chrome", "Browser", "train"),
                ("start", "start app", "Action", "validation"),
                ("firefox", "launch firefox", "Browser", "test"),
            ]
            with dataset_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("token", "context", "label", "source", "split"))
                writer.writerows(
                    (token, context, label, "unit-test-fixture", split)
                    for token, context, label, split in rows
                )

            validation = validate_dataset(
                dataset_path,
                labels_path,
                training_only=True,
            )
            self.assertTrue(validation.is_valid, validation.errors)
            self.assertEqual(len(validation.rows), 2)
            model_path = root / "models" / "candidate.joblib"
            metadata_path = root / "models" / "candidate.json"
            metadata = train_model(
                dataset_path,
                labels_path,
                model_path,
                metadata_path,
            )
            self.assertEqual(metadata["training_examples"], 2)
            self.assertEqual(metadata["test_examples_used_for_training"], 0)
            self.assertEqual(metadata["test_examples_in_dataset"], 1)
            self.assertEqual(metadata["training_split"], "train")
            self.assertEqual(len(metadata["training_example_fingerprints"]), 2)

            splits = {
                "train": validation.rows,
                "validation": [
                    {
                        "token": "start",
                        "context": "start app",
                        "label": "Action",
                    }
                ],
                "test": [
                    {
                        "token": "firefox",
                        "context": "launch firefox",
                        "label": "Browser",
                    }
                ],
            }
            independence = check_model_data_independence(metadata, splits)
            self.assertEqual(independence["status"], "verified")

    def test_real_evaluation_writes_reports_without_leaking_training_rows(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp:
            reports_dir = Path(temp) / "reports"
            summary = run_evaluation(
                reports_dir=reports_dir,
                unknown_dataset_path=Path(temp) / "missing-unknown.csv",
            )
            self.assertEqual(summary["acceptance"]["status"], "not_accepted")
            self.assertEqual(summary["evaluation"]["candidate"]["metrics"], None)
            self.assertEqual(
                summary["models"]["candidate"]["data_independence"]["status"],
                "leak_detected",
            )
            for filename in (
                "evaluation_summary.json",
                "classification_report.json",
                "confusion_matrix.csv",
                "error_analysis.csv",
                "model_comparison.json",
            ):
                self.assertTrue((reports_dir / filename).is_file(), filename)
            with (reports_dir / "confusion_matrix.csv").open(
                "r", encoding="utf-8", newline=""
            ) as file:
                confusion_rows = list(csv.reader(file))
            self.assertEqual(confusion_rows[1][0], "not_evaluated")
            with (reports_dir / "error_analysis.csv").open(
                "r", encoding="utf-8", newline=""
            ) as file:
                headers = next(csv.reader(file))
            self.assertIn("expected_label", headers)
            self.assertIn("possible_improvement", headers)

    def test_explicit_disjoint_dataset_produces_real_test_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset_path = root / "dataset.csv"
            labels_path = root / "labels.csv"
            write_registry(labels_path)
            examples = (
                ("open", "open an app", "Action", "train"),
                ("chrome", "launch chrome", "Browser", "train"),
                ("run", "run an app", "Action", "validation"),
                ("firefox", "launch firefox", "Browser", "test"),
            )
            with dataset_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("token", "context", "label", "source", "split"))
                writer.writerows(
                    (*example[:3], "unit-test-fixture", example[3])
                    for example in examples
                )
            model_dir = root / "models"
            model_path = model_dir / "candidate.joblib"
            metadata_path = model_dir / "candidate.json"
            train_model(
                dataset_path,
                labels_path,
                model_path,
                metadata_path,
            )

            summary = run_evaluation(
                dataset_path=dataset_path,
                label_path=labels_path,
                candidate_metadata_path=metadata_path,
                approved_metadata_path=root / "missing-approved.json",
                unknown_dataset_path=root / "missing-unknown.csv",
                reports_dir=root / "reports",
            )
            self.assertEqual(summary["split"]["status"], "ready")
            self.assertEqual(summary["evaluation"]["candidate"]["status"], "evaluated")
            self.assertEqual(
                summary["evaluation"]["candidate"]["metrics"]["test_examples"],
                1,
            )
            self.assertEqual(
                summary["models"]["candidate"]["data_independence"]["status"],
                "verified",
            )
            self.assertEqual(summary["acceptance"]["status"], "not_accepted")


if __name__ == "__main__":
    unittest.main()
