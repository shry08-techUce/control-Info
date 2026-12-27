from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .dataset_validation import (
        example_fingerprint,
        validate_dataset,
    )
    from .evaluation_core import (
        DEFAULT_THRESHOLDS,
        REPORT_LABELS,
        UNKNOWN_CATEGORIES,
        build_error_rows,
        check_model_data_independence,
        choose_confidence_threshold,
        create_splits,
        evaluate_predictions,
        evaluate_unknown_rows,
        predict_rows,
    )
    from .label_taxonomy import SUPPORTED_LABELS
    from .predict_model import load_model
else:
    from dataset_validation import example_fingerprint, validate_dataset
    from evaluation_core import (
        DEFAULT_THRESHOLDS,
        REPORT_LABELS,
        UNKNOWN_CATEGORIES,
        build_error_rows,
        check_model_data_independence,
        choose_confidence_threshold,
        create_splits,
        evaluate_predictions,
        evaluate_unknown_rows,
        predict_rows,
    )
    from label_taxonomy import SUPPORTED_LABELS
    from predict_model import load_model


ROOT = Path(__file__).resolve().parent.parent
DATASET_FILE = ROOT / "dataset" / "og_token_dataset.csv"
LABEL_FILE = ROOT / "dataset" / "labels.csv"
UNKNOWN_DATASET_FILE = ROOT / "dataset" / "unknown_evaluation.csv"
REPORT_DIR = ROOT / "reports"

DEFAULT_ACCEPTANCE_CRITERIA = {
    "minimum_validation_examples": 30,
    "minimum_validation_per_label_support": 3,
    "minimum_test_examples": 50,
    "minimum_per_label_support": 5,
    "minimum_accuracy": 0.85,
    "minimum_macro_f1": 0.80,
    "minimum_per_label_f1": 0.70,
    "minimum_unknown_examples": 30,
    "minimum_unknown_examples_per_category": 5,
    "minimum_unknown_rejection_rate": 0.90,
    "maximum_expected_calibration_error": 0.10,
    "confidence_thresholds": list(DEFAULT_THRESHOLDS),
}
CRITERIA_METRICS = {
    "minimum_accuracy",
    "minimum_macro_f1",
    "minimum_per_label_f1",
    "minimum_unknown_rejection_rate",
    "maximum_expected_calibration_error",
}
CRITERIA_COUNTS = {
    "minimum_validation_examples",
    "minimum_validation_per_label_support",
    "minimum_test_examples",
    "minimum_per_label_support",
    "minimum_unknown_examples",
    "minimum_unknown_examples_per_category",
}
UNKNOWN_COLUMNS = {"token", "context", "category"}
ERROR_COLUMNS = (
    "model",
    "input_example",
    "context",
    "expected_label",
    "predicted_label",
    "confidence",
    "error_category",
    "possible_improvement",
)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_criteria(path=None):
    criteria = dict(DEFAULT_ACCEPTANCE_CRITERIA)
    if path is not None:
        try:
            overrides = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid acceptance criteria JSON: {error}") from error
        if not isinstance(overrides, dict):
            raise ValueError("Acceptance criteria must be a JSON object.")
        unknown_keys = set(overrides) - set(criteria)
        if unknown_keys:
            raise ValueError(
                f"Unknown acceptance criteria: {sorted(unknown_keys)}"
            )
        criteria.update(overrides)

    for key in CRITERIA_COUNTS:
        value = criteria[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Acceptance criterion {key} must be a positive integer.")
    for key in CRITERIA_METRICS:
        value = criteria[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"Acceptance criterion {key} must be between 0 and 1.")
    thresholds = criteria["confidence_thresholds"]
    if (
        not isinstance(thresholds, list)
        or not thresholds
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
            for value in thresholds
        )
    ):
        raise ValueError(
            "confidence_thresholds must be a nonempty list of values from 0 to 1."
        )
    criteria["confidence_thresholds"] = sorted(
        {float(value) for value in thresholds}
    )
    return criteria


def load_unknown_dataset(path):
    path = Path(path)
    if not path.is_file():
        return [], {
            "status": "not_available",
            "reason": f"Unknown-input dataset not found: {path}",
            "examples": 0,
        }
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"Unknown-input CSV has no header: {path}")
        missing = UNKNOWN_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Unknown-input CSV is missing columns: {sorted(missing)}"
            )
        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            example = {
                column: (row.get(column) or "").strip()
                for column in UNKNOWN_COLUMNS
            }
            missing_values = [
                column for column, value in example.items() if not value
            ]
            if missing_values:
                raise ValueError(
                    f"Unknown-input row {line} has missing values: {missing_values}"
                )
            if example["category"] not in UNKNOWN_CATEGORIES:
                raise ValueError(
                    f"Unknown-input row {line} has unsupported category "
                    f"'{example['category']}'"
                )
            key = example_fingerprint(example["token"], example["context"])
            if key in seen:
                raise ValueError(
                    f"Unknown-input row {line} duplicates a token/context example"
                )
            seen.add(key)
            rows.append(example)
    return rows, {
        "status": "loaded",
        "reason": None,
        "examples": len(rows),
        "by_category": {
            category: sum(row["category"] == category for row in rows)
            for category in UNKNOWN_CATEGORIES
        },
    }


def _empty_classification_report(reason):
    return {
        "status": "not_evaluated",
        "reason": reason,
        "test_examples": 0,
        "accuracy": None,
        "macro_average": None,
        "weighted_average": None,
        "per_label": {
            label: {
                "precision": None,
                "recall": None,
                "f1_score": None,
                "support": 0,
            }
            for label in REPORT_LABELS
        },
        "frequent_confusions": [],
        "weak_labels": [],
        "confidence": None,
    }


def _empty_unknown_report(reason):
    return {
        "status": "not_available",
        "reason": reason,
        "examples": 0,
        "rejected": 0,
        "rejection_rate": None,
        "threshold_curve": [],
        "by_category": {
            category: {
                "examples": 0,
                "rejected": 0,
                "rejection_rate": None,
            }
            for category in UNKNOWN_CATEGORIES
        },
        "false_accepts": [],
    }


def _check_unknown_independence(metadata, unknown_rows):
    outcome = check_model_data_independence(
        metadata,
        {"validation": unknown_rows, "test": []},
    )
    if outcome["status"] != "verified":
        return outcome
    return {
        "status": "verified",
        "reason": "Unknown inputs are disjoint from model training fingerprints.",
        "test_overlap_count": 0,
        "validation_overlap_count": 0,
    }


def _threshold_for(metadata):
    configuration = metadata.get("model_configuration", {})
    if not isinstance(configuration, dict):
        return 0.55
    threshold = configuration.get("confidence_threshold", 0.55)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        return 0.55
    return float(threshold)


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_confusion_matrix(path, matrix):
    labels = list(REPORT_LABELS)
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["status", "actual_label", *labels])
        if matrix is None:
            writer.writerow(["not_evaluated", "", *("" for _ in labels)])
            return
        for label, counts in zip(labels, matrix):
            writer.writerow(["evaluated", label, *counts])


def _write_error_analysis(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ERROR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _metric_gate(actual, criterion, comparison=">="):
    if actual is None:
        return False
    if comparison == "<=":
        return actual <= criterion
    return actual >= criterion


def _acceptance_gates(
    criteria,
    validation_passed,
    supported_metadata_valid,
    split_info,
    models,
    reports,
    comparison,
    unknown_reports,
):
    candidate = models.get("candidate")
    candidate_report = reports.get("candidate", {})
    metrics = candidate_report.get("metrics")
    confidence = metrics.get("confidence") if metrics else None
    test_count = metrics.get("test_examples") if metrics else None
    per_label = metrics.get("per_label") if metrics else {}
    validation_distribution = (
        split_info.get("splits", {}).get("validation", {}).get("class_distribution", {})
    )
    validation_count = (
        split_info.get("splits", {}).get("validation", {}).get("examples")
    )
    trained_labels = (
        set(candidate["metadata"].get("trained_labels", []))
        if candidate and candidate.get("metadata")
        else set()
    )
    candidate_independence = candidate_report.get("data_independence", {})
    unknown = unknown_reports.get("candidate", {})

    per_label_f1_pass = bool(metrics) and all(
        per_label.get(label, {}).get("support", 0)
        >= criteria["minimum_per_label_support"]
        and per_label[label]["f1_score"] >= criteria["minimum_per_label_f1"]
        for label in SUPPORTED_LABELS
    )
    unknown_categories = unknown.get("by_category", {})
    unknown_coverage_pass = (
        unknown.get("status") == "evaluated"
        and unknown.get("examples", 0) >= criteria["minimum_unknown_examples"]
        and all(
            unknown_categories.get(category, {}).get("examples", 0)
            >= criteria["minimum_unknown_examples_per_category"]
            for category in UNKNOWN_CATEGORIES
        )
    )
    gates = [
        {
            "name": "dataset_validation",
            "passed": validation_passed,
            "actual": validation_passed,
            "required": True,
        },
        {
            "name": "supported_label_registry_alignment",
            "passed": supported_metadata_valid,
            "actual": supported_metadata_valid,
            "required": True,
        },
        {
            "name": "independent_train_validation_test_splits",
            "passed": split_info.get("status") == "ready",
            "actual": split_info.get("status"),
            "required": "ready",
        },
        {
            "name": "candidate_metadata_valid",
            "passed": bool(candidate and candidate.get("status") == "loaded"),
            "actual": candidate.get("status") if candidate else "missing",
            "required": "loaded",
        },
        {
            "name": "no_candidate_test_or_validation_leakage",
            "passed": candidate_independence.get("status") == "verified",
            "actual": candidate_independence.get("status", "not_checked"),
            "required": "verified",
        },
        {
            "name": "minimum_validation_examples",
            "passed": validation_count is not None
            and validation_count >= criteria["minimum_validation_examples"],
            "actual": validation_count,
            "required": criteria["minimum_validation_examples"],
        },
        {
            "name": "minimum_validation_per_label_support",
            "passed": split_info.get("status") == "ready"
            and all(
                validation_distribution.get(label, 0)
                >= criteria["minimum_validation_per_label_support"]
                for label in SUPPORTED_LABELS
            ),
            "actual": validation_distribution,
            "required": criteria["minimum_validation_per_label_support"],
        },
        {
            "name": "supported_label_coverage",
            "passed": trained_labels == set(SUPPORTED_LABELS),
            "actual": sorted(trained_labels),
            "required": list(SUPPORTED_LABELS),
        },
        {
            "name": "minimum_test_examples",
            "passed": test_count is not None
            and test_count >= criteria["minimum_test_examples"],
            "actual": test_count,
            "required": criteria["minimum_test_examples"],
        },
        {
            "name": "minimum_accuracy",
            "passed": _metric_gate(
                metrics.get("accuracy") if metrics else None,
                criteria["minimum_accuracy"],
            ),
            "actual": metrics.get("accuracy") if metrics else None,
            "required": criteria["minimum_accuracy"],
        },
        {
            "name": "minimum_macro_f1",
            "passed": _metric_gate(
                metrics.get("macro_average", {}).get("f1-score")
                if metrics
                else None,
                criteria["minimum_macro_f1"],
            ),
            "actual": (
                metrics.get("macro_average", {}).get("f1-score")
                if metrics
                else None
            ),
            "required": criteria["minimum_macro_f1"],
        },
        {
            "name": "minimum_per_label_f1_and_support",
            "passed": per_label_f1_pass,
            "actual": per_label,
            "required": {
                "minimum_f1": criteria["minimum_per_label_f1"],
                "minimum_support": criteria["minimum_per_label_support"],
            },
        },
        {
            "name": "maximum_expected_calibration_error",
            "passed": _metric_gate(
                confidence.get("expected_calibration_error_10_bins")
                if confidence
                else None,
                criteria["maximum_expected_calibration_error"],
                comparison="<=",
            ),
            "actual": (
                confidence.get("expected_calibration_error_10_bins")
                if confidence
                else None
            ),
            "required": criteria["maximum_expected_calibration_error"],
        },
        {
            "name": "unknown_rejection_coverage",
            "passed": unknown_coverage_pass,
            "actual": {
                "status": unknown.get("status"),
                "examples": unknown.get("examples"),
                "by_category": unknown_categories,
            },
            "required": {
                "minimum_examples": criteria["minimum_unknown_examples"],
                "minimum_per_category": criteria[
                    "minimum_unknown_examples_per_category"
                ],
            },
        },
        {
            "name": "minimum_unknown_rejection_rate",
            "passed": _metric_gate(
                unknown.get("rejection_rate"),
                criteria["minimum_unknown_rejection_rate"],
            ),
            "actual": unknown.get("rejection_rate"),
            "required": criteria["minimum_unknown_rejection_rate"],
        },
        {
            "name": "approved_model_regression_comparison",
            "passed": comparison.get("status") == "evaluated",
            "actual": comparison.get("status"),
            "required": "evaluated on identical test rows",
        },
    ]
    return {
        "status": (
            "eligible_for_manual_review"
            if all(gate["passed"] for gate in gates)
            else "not_accepted"
        ),
        "automatic_deployment": False,
        "gates": gates,
        "failed_gates": [gate["name"] for gate in gates if not gate["passed"]],
    }


def _compare_models(reports, test_size):
    candidate = reports.get("candidate", {}).get("metrics")
    approved = reports.get("approved", {}).get("metrics")
    if not candidate or not approved:
        unavailable = [
            name
            for name in ("candidate", "approved")
            if not reports.get(name, {}).get("metrics")
        ]
        return {
            "status": "not_evaluated",
            "test_examples": test_size,
            "reason": (
                "Regression comparison requires both models to have verified "
                "training-data independence and predictions on the same test rows."
            ),
            "unavailable_models": unavailable,
            "overall_metric_changes": {
                "accuracy": None,
                "macro_f1": None,
                "weighted_f1": None,
            },
            "per_label": {
                label: {
                    "approved_f1": None,
                    "candidate_f1": None,
                    "change": None,
                    "status": "not_compared",
                }
                for label in SUPPORTED_LABELS
            },
            "newly_introduced_errors": None,
            "corrected_errors": None,
            "newly_introduced_error_examples": [],
            "corrected_error_examples": [],
        }

    approved_labels = reports["approved"]["test_predictions"]
    candidate_labels = reports["candidate"]["test_predictions"]
    comparison = {
        "status": "evaluated",
        "test_examples": test_size,
        "overall_metric_changes": {
            "accuracy": candidate["accuracy"] - approved["accuracy"],
            "macro_f1": (
                candidate["macro_average"]["f1-score"]
                - approved["macro_average"]["f1-score"]
            ),
            "weighted_f1": (
                candidate["weighted_average"]["f1-score"]
                - approved["weighted_average"]["f1-score"]
            ),
        },
        "per_label": {},
        "newly_introduced_errors": 0,
        "corrected_errors": 0,
        "newly_introduced_error_examples": [],
        "corrected_error_examples": [],
    }
    for label in SUPPORTED_LABELS:
        approved_f1 = approved["per_label"][label]["f1_score"]
        candidate_f1 = candidate["per_label"][label]["f1_score"]
        delta = candidate_f1 - approved_f1
        comparison["per_label"][label] = {
            "approved_f1": approved_f1,
            "candidate_f1": candidate_f1,
            "change": delta,
            "status": (
                "improved"
                if delta > 1e-12
                else "degraded"
                if delta < -1e-12
                else "unchanged"
            ),
        }
    for approved_prediction, candidate_prediction in zip(
        approved_labels, candidate_labels
    ):
        approved_correct = approved_prediction["correct"]
        candidate_correct = candidate_prediction["correct"]
        if approved_correct and not candidate_correct:
            comparison["newly_introduced_errors"] += 1
            comparison["newly_introduced_error_examples"].append(
                {
                    "input_example": candidate_prediction["input_example"],
                    "context": candidate_prediction["context"],
                    "expected_label": candidate_prediction["expected_label"],
                    "approved_prediction": approved_prediction["predicted_label"],
                    "candidate_prediction": candidate_prediction["predicted_label"],
                    "candidate_confidence": candidate_prediction["confidence"],
                }
            )
        elif candidate_correct and not approved_correct:
            comparison["corrected_errors"] += 1
            comparison["corrected_error_examples"].append(
                {
                    "input_example": candidate_prediction["input_example"],
                    "context": candidate_prediction["context"],
                    "expected_label": candidate_prediction["expected_label"],
                    "approved_prediction": approved_prediction["predicted_label"],
                    "candidate_prediction": candidate_prediction["predicted_label"],
                    "candidate_confidence": candidate_prediction["confidence"],
                }
            )
    return comparison


def _compare_unknown_rejection(unknown_reports):
    candidate = unknown_reports.get("candidate", {})
    approved = unknown_reports.get("approved", {})
    if (
        candidate.get("status") != "evaluated"
        or approved.get("status") != "evaluated"
    ):
        return {
            "status": "not_evaluated",
            "reason": (
                "Both models need independent unknown-input predictions to compare "
                "rejection performance."
            ),
            "approved_rejection_rate": None,
            "candidate_rejection_rate": None,
            "change": None,
            "by_category": {
                category: {
                    "approved_rejection_rate": None,
                    "candidate_rejection_rate": None,
                    "change": None,
                }
                for category in UNKNOWN_CATEGORIES
            },
        }
    per_category = {}
    for category in UNKNOWN_CATEGORIES:
        approved_rate = approved["by_category"][category]["rejection_rate"]
        candidate_rate = candidate["by_category"][category]["rejection_rate"]
        per_category[category] = {
            "approved_rejection_rate": approved_rate,
            "candidate_rejection_rate": candidate_rate,
            "change": (
                candidate_rate - approved_rate
                if approved_rate is not None and candidate_rate is not None
                else None
            ),
        }
    return {
        "status": "evaluated",
        "examples": candidate["examples"],
        "approved_rejection_rate": approved["rejection_rate"],
        "candidate_rejection_rate": candidate["rejection_rate"],
        "change": candidate["rejection_rate"] - approved["rejection_rate"],
        "by_category": per_category,
    }


def run_evaluation(
    dataset_path=DATASET_FILE,
    label_path=LABEL_FILE,
    candidate_metadata_path=None,
    approved_metadata_path=None,
    unknown_dataset_path=UNKNOWN_DATASET_FILE,
    reports_dir=REPORT_DIR,
    criteria=None,
    random_state=42,
):
    criteria = criteria or dict(DEFAULT_ACCEPTANCE_CRITERIA)
    dataset_path = Path(dataset_path)
    reports_dir = Path(reports_dir)
    dataset_sha256 = _sha256_file(dataset_path) if dataset_path.is_file() else None
    validation = validate_dataset(dataset_path, Path(label_path))
    rows = validation.rows
    if validation.is_valid:
        split_data, split_info = create_splits(rows, random_state=random_state)
    else:
        split_data = None
        split_info = {
            "status": "blocked",
            "method": "dataset_validation",
            "random_state": random_state,
            "reasons": [
                "Dataset validation failed: " + "; ".join(validation.errors)
            ],
            "splits": {
                name: {
                    "examples": 0,
                    "class_distribution": {
                        label: 0 for label in SUPPORTED_LABELS
                    },
                    "example_fingerprints": [],
                }
                for name in ("train", "validation", "test")
            },
            "cross_split_group_conflicts": 0,
        }
    if split_data is None:
        split_for_overlap = {"train": [], "validation": [], "test": rows}
    else:
        split_for_overlap = split_data

    loaded_models = {}
    for name in ("candidate", "approved"):
        try:
            model, metadata = load_model(
                name,
                candidate_metadata_path
                if name == "candidate"
                else approved_metadata_path,
            )
            loaded_models[name] = {
                "status": "loaded",
                "model": model,
                "metadata": metadata,
                "error": None,
            }
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
            loaded_models[name] = {
                "status": "invalid",
                "model": None,
                "metadata": None,
                "error": str(error),
            }

    model_reports = {}
    error_rows = []
    empty_reason = (
        "; ".join(split_info.get("reasons", []))
        or "Independent train/validation/test splits are unavailable."
    )
    for name, loaded in loaded_models.items():
        if loaded["status"] != "loaded":
            model_reports[name] = {
                "status": "invalid",
                "error": loaded["error"],
                "metrics": None,
                "threshold_selection": None,
                "confidence": None,
                "data_independence": {
                    "status": "not_checked",
                    "reason": "Model failed metadata or artifact validation.",
                },
                "test_predictions": [],
            }
            continue

        independence = check_model_data_independence(
            loaded["metadata"],
            split_for_overlap,
            dataset_sha256=dataset_sha256,
        )
        report = {
            "status": "not_evaluated",
            "error": None,
            "metrics": None,
            "threshold_selection": {
                "status": "not_tuned",
                "reason": empty_reason,
                "selected_threshold": _threshold_for(loaded["metadata"]),
            },
            "confidence": None,
            "data_independence": independence,
            "test_predictions": [],
        }
        if split_data is None:
            report["reason"] = empty_reason
        elif split_info.get("status") != "ready":
            report["reason"] = "; ".join(split_info.get("reasons", []))
        elif independence["status"] != "verified":
            report["reason"] = independence["reason"]
        else:
            validation_rows = split_data["validation"]
            test_rows = split_data["test"]
            validation_labels = [row["label"] for row in validation_rows]
            validation_raw = predict_rows(
                loaded["model"],
                loaded["metadata"],
                validation_rows,
            )
            threshold, selection = choose_confidence_threshold(
                validation_labels,
                validation_raw,
                criteria["confidence_thresholds"],
            )
            if threshold is None:
                threshold = _threshold_for(loaded["metadata"])
            report["threshold_selection"] = selection
            report["threshold_selection"]["selected_threshold"] = threshold

            test_labels = [row["label"] for row in test_rows]
            test_raw = predict_rows(
                loaded["model"],
                loaded["metadata"],
                test_rows,
            )
            metrics, matrix, final_predictions = evaluate_predictions(
                test_labels,
                test_raw,
                threshold,
                criteria["confidence_thresholds"],
            )
            report["status"] = "evaluated"
            report["metrics"] = metrics
            report["confidence"] = metrics["confidence"] if metrics else None
            report["confusion_matrix"] = matrix
            report["reason"] = None
            prediction_details = []
            for row, expected, raw_prediction, final_label in zip(
                test_rows,
                test_labels,
                test_raw,
                final_predictions,
            ):
                prediction_details.append(
                    {
                        "input_example": row["token"],
                        "context": row["context"],
                        "expected_label": expected,
                        "predicted_label": final_label,
                        "confidence": round(raw_prediction["confidence"], 6),
                        "correct": final_label == expected,
                    }
                )
            report["test_predictions"] = prediction_details
            error_rows.extend(
                build_error_rows(
                    name,
                    test_rows,
                    test_labels,
                    test_raw,
                    threshold,
                )
            )
        model_reports[name] = report

    unknown_rows, unknown_dataset_status = load_unknown_dataset(
        unknown_dataset_path
    )
    unknown_reports = {}
    for name, loaded in loaded_models.items():
        if loaded["status"] != "loaded":
            unknown_reports[name] = _empty_unknown_report(
                "Model failed metadata or artifact validation."
            )
            continue
        if not unknown_rows:
            unknown_reports[name] = _empty_unknown_report(
                unknown_dataset_status["reason"]
            )
            continue
        independence = _check_unknown_independence(
            loaded["metadata"],
            unknown_rows,
        )
        if independence["status"] != "verified":
            unknown_reports[name] = _empty_unknown_report(independence["reason"])
            unknown_reports[name]["data_independence"] = independence
            continue
        threshold = model_reports[name]["threshold_selection"].get(
            "selected_threshold",
            _threshold_for(loaded["metadata"]),
        )
        unknown_report = evaluate_unknown_rows(
            loaded["model"],
            loaded["metadata"],
            unknown_rows,
            threshold,
            criteria["confidence_thresholds"],
        )
        unknown_report["data_independence"] = independence
        unknown_reports[name] = unknown_report
        for false_accept in unknown_report["false_accepts"]:
            error_rows.append(
                {
                    "model": name,
                    "input_example": false_accept["token"],
                    "context": false_accept["context"],
                    "expected_label": "Unknown",
                    "predicted_label": false_accept["predicted_label"],
                    "confidence": false_accept["confidence"],
                    "error_category": (
                        f"unknown_false_accept:{false_accept['category']}"
                    ),
                    "possible_improvement": (
                        "Add independently labeled unknown examples in this category "
                        "and assess rejection thresholds on validation data."
                    ),
                }
            )

    comparison = _compare_models(
        model_reports,
        len(split_data["test"]) if split_data is not None else None,
    )
    comparison["unknown_rejection"] = _compare_unknown_rejection(unknown_reports)

    candidate_model = loaded_models.get("candidate")
    if candidate_model and candidate_model.get("metadata"):
        supported_metadata_valid = set(
            candidate_model["metadata"].get("supported_labels", [])
        ) == set(SUPPORTED_LABELS)
    else:
        supported_metadata_valid = False
    acceptance = _acceptance_gates(
        criteria,
        validation.is_valid,
        supported_metadata_valid,
        split_info,
        loaded_models,
        model_reports,
        comparison,
        unknown_reports,
    )

    candidate_report = model_reports.get("candidate", {})
    classification_report_data = (
        candidate_report["metrics"]
        if candidate_report.get("metrics")
        else _empty_classification_report(
            candidate_report.get("reason")
            or candidate_report.get("error")
            or empty_reason
        )
    )
    matrix = candidate_report.get("confusion_matrix")
    summary = {
        "report_schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path),
            "sha256": dataset_sha256,
            "validated": validation.is_valid,
            "validation_errors": validation.errors,
            "validation_warnings": validation.warnings,
            "validated_rows": len(rows),
            "duplicate_count": validation.duplicate_count,
            "class_distribution": validation.class_counts,
        },
        "split": split_info,
        "models": {
            name: {
                "status": loaded["status"],
                "model_version": (
                    loaded["metadata"].get("model_version")
                    if loaded["metadata"]
                    else None
                ),
                "algorithm": (
                    loaded["metadata"].get("algorithm")
                    if loaded["metadata"]
                    else None
                ),
                "artifact_sha256": (
                    loaded["metadata"].get("artifact_sha256")
                    if loaded["metadata"]
                    else None
                ),
                "integrity_status": (
                    loaded["metadata"].get("integrity_status")
                    if loaded["metadata"]
                    else None
                ),
                "error": loaded["error"],
                "data_independence": model_reports[name]["data_independence"],
            }
            for name, loaded in loaded_models.items()
        },
        "evaluation": {
            name: {
                "status": report["status"],
                "reason": report.get("reason") or report.get("error"),
                "metrics": report["metrics"],
                "threshold_selection": report["threshold_selection"],
                "confidence": report["confidence"],
            }
            for name, report in model_reports.items()
        },
        "unknown_rejection": {
            "dataset": unknown_dataset_status,
            "models": unknown_reports,
        },
        "comparison": comparison,
        "acceptance": acceptance,
        "acceptance_criteria": criteria,
        "deployment_action": "none",
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    _write_json(reports_dir / "evaluation_summary.json", summary)
    _write_json(
        reports_dir / "classification_report.json",
        {
            "status": classification_report_data["status"],
            "reason": (
                candidate_report.get("reason")
                or candidate_report.get("error")
                or empty_reason
                if classification_report_data["status"] == "not_evaluated"
                else None
            ),
            "candidate": classification_report_data,
            "approved": model_reports.get("approved", {}).get("metrics"),
        },
    )
    _write_confusion_matrix(reports_dir / "confusion_matrix.csv", matrix)
    _write_error_analysis(reports_dir / "error_analysis.csv", error_rows)
    _write_json(reports_dir / "model_comparison.json", comparison)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate OG classifier candidates without deploying them."
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE)
    parser.add_argument("--labels", type=Path, default=LABEL_FILE)
    parser.add_argument("--unknown-dataset", type=Path, default=UNKNOWN_DATASET_FILE)
    parser.add_argument("--candidate-metadata", type=Path)
    parser.add_argument("--approved-metadata", type=Path)
    parser.add_argument("--criteria", type=Path)
    parser.add_argument("--reports-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        criteria = load_criteria(args.criteria)
        summary = run_evaluation(
            dataset_path=args.dataset,
            label_path=args.labels,
            candidate_metadata_path=args.candidate_metadata,
            approved_metadata_path=args.approved_metadata,
            unknown_dataset_path=args.unknown_dataset,
            reports_dir=args.reports_dir,
            criteria=criteria,
            random_state=args.random_state,
        )
    except (OSError, RuntimeError, TypeError, ValueError, csv.Error) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from error

    print("Evaluation status:", summary["acceptance"]["status"])
    print("Reports saved:", args.reports_dir)
    if summary["acceptance"]["failed_gates"]:
        print("Failed acceptance gates:", ", ".join(summary["acceptance"]["failed_gates"]))


if __name__ == "__main__":
    main()
