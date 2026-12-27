from __future__ import annotations

from collections import Counter, defaultdict
from math import isclose, isfinite
from statistics import mean, median

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .dataset_validation import (
        example_fingerprint,
        normalize_fingerprint_text,
        text_fingerprint,
    )
    from .label_taxonomy import SUPPORTED_LABELS, UNKNOWN_LABEL
    from .text_preprocessing import model_input
else:
    from dataset_validation import (
        example_fingerprint,
        normalize_fingerprint_text,
        text_fingerprint,
    )
    from label_taxonomy import SUPPORTED_LABELS, UNKNOWN_LABEL
    from text_preprocessing import model_input


SPLIT_NAMES = ("train", "validation", "test")
AUTO_SPLIT_FOLDS = 5
DEFAULT_THRESHOLDS = (0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9)
UNKNOWN_CATEGORIES = (
    "unsupported_word",
    "ambiguous_word",
    "unknown_application",
    "unknown_domain",
    "invalid_path",
    "unrecognized_phrase",
)
REPORT_LABELS = (*SUPPORTED_LABELS, UNKNOWN_LABEL)


def _split_group_ids(rows):
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    owners = {}
    for index, row in enumerate(rows):
        keys = (
            ("token", normalize_fingerprint_text(row["token"])),
            ("context", normalize_fingerprint_text(row["context"])),
        )
        for key in keys:
            if key in owners:
                union(index, owners[key])
            else:
                owners[key] = index

    return [find(index) for index in range(len(rows))]


def _partition_groups(rows_by_split):
    all_rows = []
    index_to_split = []
    for split_name in SPLIT_NAMES:
        rows = rows_by_split.get(split_name, [])
        all_rows.extend(rows)
        index_to_split.extend([split_name] * len(rows))
    group_ids = _split_group_ids(all_rows)
    group_splits = defaultdict(set)
    for group_id, split_name in zip(group_ids, index_to_split):
        group_splits[group_id].add(split_name)
    return [
        group_id
        for group_id, split_names in group_splits.items()
        if len(split_names) > 1
    ]


def _distribution(rows):
    counts = Counter(row["label"] for row in rows)
    return {label: counts.get(label, 0) for label in SUPPORTED_LABELS}


def _split_summary(rows_by_split):
    return {
        split_name: {
            "examples": len(rows_by_split.get(split_name, [])),
            "class_distribution": _distribution(rows_by_split.get(split_name, [])),
            "example_fingerprints": sorted(
                example_fingerprint(row["token"], row["context"])
                for row in rows_by_split.get(split_name, [])
            ),
        }
        for split_name in SPLIT_NAMES
    }


def create_splits(rows, random_state=42):
    if rows and all("split" in row for row in rows):
        rows_by_split = {
            name: [row for row in rows if row.get("split") == name]
            for name in SPLIT_NAMES
        }
        empty_splits = [
            name for name, split_rows in rows_by_split.items() if not split_rows
        ]
        conflicts = _partition_groups(rows_by_split)
        reasons = []
        if empty_splits:
            reasons.append(f"Explicit split is empty: {', '.join(empty_splits)}")
        if conflicts:
            reasons.append(
                f"{len(conflicts)} token/context groups occur in multiple splits"
            )
        return rows_by_split, {
            "status": "blocked" if reasons else "ready",
            "method": "explicit_split_column",
            "random_state": random_state,
            "reasons": reasons,
            "splits": _split_summary(rows_by_split),
            "cross_split_group_conflicts": len(conflicts),
        }

    if not rows:
        return None, {
            "status": "blocked",
            "method": "automatic_group_stratified",
            "random_state": random_state,
            "reasons": ["No validated rows are available to split."],
            "splits": _split_summary({}),
            "cross_split_group_conflicts": 0,
        }

    labels = [row["label"] for row in rows]
    groups = _split_group_ids(rows)
    label_counts = Counter(labels)
    groups_by_label = {
        label: {group_id for group_id, item_label in zip(groups, labels) if item_label == label}
        for label in label_counts
    }
    insufficient = {
        label: {
            "examples": label_counts[label],
            "independent_groups": len(groups_by_label[label]),
        }
        for label in sorted(label_counts)
        if label_counts[label] < AUTO_SPLIT_FOLDS
        or len(groups_by_label[label]) < AUTO_SPLIT_FOLDS
    }
    if insufficient:
        return None, {
            "status": "blocked",
            "method": "automatic_group_stratified",
            "random_state": random_state,
            "reasons": [
                "Five independent examples/groups per represented label are "
                "required for reproducible train/validation/test stratification.",
                "Insufficient labels: "
                + ", ".join(
                    f"{label} ({details['examples']} examples, "
                    f"{details['independent_groups']} independent groups)"
                    for label, details in insufficient.items()
                ),
            ],
            "splits": _split_summary({}),
            "cross_split_group_conflicts": 0,
        }

    try:
        outer = StratifiedGroupKFold(
            n_splits=AUTO_SPLIT_FOLDS,
            shuffle=True,
            random_state=random_state,
        )
        candidates = []
        for fold_index, (development_indices, test_indices) in enumerate(
            outer.split(list(range(len(rows))), labels, groups)
        ):
            development_rows = [rows[index] for index in development_indices]
            development_labels = [labels[index] for index in development_indices]
            development_groups = [groups[index] for index in development_indices]
            inner = StratifiedGroupKFold(
                n_splits=AUTO_SPLIT_FOLDS - 1,
                shuffle=True,
                random_state=random_state + fold_index + 1,
            )
            for train_local, validation_local in inner.split(
                list(range(len(development_rows))),
                development_labels,
                development_groups,
            ):
                rows_by_split = {
                    "train": [development_rows[index] for index in train_local],
                    "validation": [
                        development_rows[index] for index in validation_local
                    ],
                    "test": [rows[index] for index in test_indices],
                }
                if any(not rows_by_split[name] for name in SPLIT_NAMES):
                    continue
                if any(
                    not set(row["label"] for row in rows_by_split[name])
                    >= set(label_counts)
                    for name in SPLIT_NAMES
                ):
                    continue
                proportions = {"train": 0.6, "validation": 0.2, "test": 0.2}
                size_error = sum(
                    abs(len(rows_by_split[name]) / len(rows) - proportions[name])
                    for name in SPLIT_NAMES
                )
                class_error = sum(
                    abs(
                        sum(row["label"] == label for row in rows_by_split[name])
                        / len(rows_by_split[name])
                        - label_counts[label] / len(rows)
                    )
                    for name in SPLIT_NAMES
                    for label in label_counts
                )
                candidates.append((size_error + class_error, rows_by_split))
        if not candidates:
            return None, {
                "status": "blocked",
                "method": "automatic_group_stratified",
                "random_state": random_state,
                "reasons": [
                    "Group-aware stratification could not place every represented "
                    "label in train, validation, and test without group leakage."
                ],
                "splits": _split_summary({}),
                "cross_split_group_conflicts": 0,
            }
        _, selected = min(candidates, key=lambda candidate: candidate[0])
    except ValueError as error:
        return None, {
            "status": "blocked",
            "method": "automatic_group_stratified",
            "random_state": random_state,
            "reasons": [f"Stratified group split failed: {error}"],
            "splits": _split_summary({}),
            "cross_split_group_conflicts": 0,
        }

    conflicts = _partition_groups(selected)
    return selected, {
        "status": "blocked" if conflicts else "ready",
        "method": "automatic_group_stratified",
        "random_state": random_state,
        "ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "reasons": (
            [f"{len(conflicts)} token/context groups cross split boundaries"]
            if conflicts
            else []
        ),
        "splits": _split_summary(selected),
        "cross_split_group_conflicts": len(conflicts),
    }


def check_model_data_independence(metadata, rows_by_split, dataset_sha256=None):
    test_rows = rows_by_split.get("test", [])
    validation_rows = rows_by_split.get("validation", [])
    training_examples = metadata.get("training_example_fingerprints")
    training_tokens = metadata.get("training_token_fingerprints")
    training_contexts = metadata.get("training_context_fingerprints")

    if not isinstance(training_examples, list) or not isinstance(
        training_tokens, list
    ) or not isinstance(training_contexts, list):
        if (
            dataset_sha256
            and metadata.get("dataset_version_sha256") == dataset_sha256
        ):
            return {
                "status": "leak_detected",
                "reason": (
                    "Model training dataset hash matches the evaluation dataset; "
                    "the test rows cannot be considered independent."
                ),
                "test_overlap_count": len(test_rows),
                "validation_overlap_count": len(validation_rows),
            }
        return {
            "status": "unverified",
            "reason": (
                "Model metadata lacks training-example/token/context fingerprints; "
                "independence from validation and test data cannot be verified."
            ),
            "test_overlap_count": None,
            "validation_overlap_count": None,
        }

    if not all(
        isinstance(value, str) and len(value) == 64
        for value in (*training_examples, *training_tokens, *training_contexts)
    ):
        return {
            "status": "invalid_provenance",
            "reason": "Training data fingerprints in model metadata are invalid.",
            "test_overlap_count": None,
            "validation_overlap_count": None,
        }
    expected_examples = metadata.get("training_examples")
    if (
        isinstance(expected_examples, bool)
        or not isinstance(expected_examples, int)
        or expected_examples < 1
        or len(training_examples) != expected_examples
        or len(training_tokens) != expected_examples
        or len(training_contexts) != expected_examples
    ):
        return {
            "status": "invalid_provenance",
            "reason": (
                "Fingerprint counts do not match model metadata training_examples."
            ),
            "test_overlap_count": None,
            "validation_overlap_count": None,
        }

    example_set = set(training_examples)
    token_set = set(training_tokens)
    context_set = set(training_contexts)

    def overlap(rows):
        matching_examples = sum(
            example_fingerprint(row["token"], row["context"]) in example_set
            for row in rows
        )
        matching_tokens = sum(
            text_fingerprint(row["token"]) in token_set for row in rows
        )
        matching_contexts = sum(
            text_fingerprint(row["context"]) in context_set for row in rows
        )
        return matching_examples, matching_tokens, matching_contexts

    test_overlaps = overlap(test_rows)
    validation_overlaps = overlap(validation_rows)
    test_overlap_count = sum(test_overlaps)
    validation_overlap_count = sum(validation_overlaps)
    if test_overlap_count or validation_overlap_count:
        return {
            "status": "leak_detected",
            "reason": (
                "Training examples, tokens, or contexts overlap validation/test data."
            ),
            "test_overlap_count": test_overlap_count,
            "validation_overlap_count": validation_overlap_count,
        }
    return {
        "status": "verified",
        "reason": "Training fingerprints are disjoint from validation and test rows.",
        "test_overlap_count": 0,
        "validation_overlap_count": 0,
    }


def predict_rows(model, metadata, rows):
    records = []
    classes = [str(label) for label in model.classes_]
    for row in rows:
        text = model_input(row["token"], row["context"], metadata, model)
        probabilities = [float(value) for value in model.predict_proba([text])[0]]
        if len(probabilities) != len(classes):
            raise ValueError("Model probabilities do not match its class list.")
        if (
            any(
                not isfinite(value) or not 0.0 <= value <= 1.0
                for value in probabilities
            )
            or not isclose(sum(probabilities), 1.0, rel_tol=1e-5, abs_tol=1e-5)
        ):
            raise ValueError("Model produced an invalid probability distribution.")
        best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
        records.append(
            {
                "predicted_label": classes[best_index],
                "confidence": probabilities[best_index],
                "probabilities": dict(zip(classes, probabilities)),
            }
        )
    return records


def choose_confidence_threshold(y_true, records, thresholds=DEFAULT_THRESHOLDS):
    if not y_true:
        return None, {"status": "not_tuned", "reason": "Validation split is empty."}
    labels = sorted(
        set(y_true)
        | {label for record in records for label in record["probabilities"]}
        | {UNKNOWN_LABEL}
    )
    scored = []
    for threshold in thresholds:
        predictions = [
            record["predicted_label"]
            if record["confidence"] >= threshold
            else UNKNOWN_LABEL
            for record in records
        ]
        score = float(
            f1_score(
                y_true,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
        scored.append({"threshold": float(threshold), "macro_f1": score})
    selected = max(scored, key=lambda result: (result["macro_f1"], result["threshold"]))
    return selected["threshold"], {
        "status": "tuned_on_validation",
        "selected_threshold": selected["threshold"],
        "validation_macro_f1": selected["macro_f1"],
        "threshold_scores": scored,
    }


def evaluate_predictions(y_true, records, threshold, thresholds=DEFAULT_THRESHOLDS):
    if not y_true:
        return None, None, None
    labels = list(REPORT_LABELS)
    predictions = [
        record["predicted_label"]
        if record["confidence"] >= threshold
        else UNKNOWN_LABEL
        for record in records
    ]
    raw_predictions = [record["predicted_label"] for record in records]
    confidences = [float(record["confidence"]) for record in records]
    report = classification_report(
        y_true,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_label = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1_score": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    metrics = {
        "status": "evaluated",
        "test_examples": len(y_true),
        "metric_label_set": labels,
        "zero_division": 0,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_average": {
            key: float(report["macro avg"][key])
            for key in ("precision", "recall", "f1-score")
        },
        "weighted_average": {
            key: float(report["weighted avg"][key])
            for key in ("precision", "recall", "f1-score")
        },
        "per_label": per_label,
    }
    matrix = confusion_matrix(y_true, predictions, labels=labels).tolist()

    confidence_bins = []
    for bin_index in range(10):
        lower = bin_index / 10
        upper = (bin_index + 1) / 10
        indices = [
            index
            for index, confidence in enumerate(confidences)
            if lower <= confidence < upper
            or (bin_index == 9 and confidence == 1.0)
        ]
        if indices:
            confidence_bins.append(
                {
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "count": len(indices),
                    "mean_confidence": mean(confidences[index] for index in indices),
                    "accuracy": mean(
                        raw_predictions[index] == y_true[index] for index in indices
                    ),
                }
            )
    ece = sum(
        item["count"]
        / len(y_true)
        * abs(item["accuracy"] - item["mean_confidence"])
        for item in confidence_bins
    )
    brier_rows = [
        (truth, record["probabilities"])
        for truth, record in zip(y_true, records)
        if truth in record["probabilities"]
    ]
    brier_score = (
        mean(
            sum(
                (
                    probability
                    - (1.0 if truth == class_name else 0.0)
                )
                ** 2
                for class_name, probability in probabilities.items()
            )
            for truth, probabilities in brier_rows
        )
        if brier_rows
        else None
    )
    confidence_metrics = {
        "status": "evaluated",
        "distribution": {
            "min": min(confidences),
            "max": max(confidences),
            "mean": mean(confidences),
            "median": median(confidences),
        },
        "expected_calibration_error_10_bins": ece,
        "multiclass_brier_score": brier_score,
        "brier_scored_examples": len(brier_rows),
        "brier_excluded_examples": len(y_true) - len(brier_rows),
        "threshold_curve": [],
    }
    for confidence_threshold in thresholds:
        accepted = [
            index
            for index, confidence in enumerate(confidences)
            if confidence >= confidence_threshold
        ]
        correct = sum(
            raw_predictions[index] == y_true[index] for index in accepted
        )
        confidence_metrics["threshold_curve"].append(
            {
                "threshold": float(confidence_threshold),
                "accepted_examples": len(accepted),
                "coverage": len(accepted) / len(y_true),
                "accepted_correct": correct,
                "selective_accuracy": correct / len(accepted) if accepted else None,
                "rejection_rate": 1.0 - len(accepted) / len(y_true),
            }
        )
    frequent_confusions = []
    for actual_index, actual_label in enumerate(labels):
        for predicted_index, predicted_label in enumerate(labels):
            count = int(matrix[actual_index][predicted_index])
            if actual_label != predicted_label and count:
                frequent_confusions.append(
                    {
                        "actual": actual_label,
                        "predicted": predicted_label,
                        "count": count,
                    }
                )
    metrics["frequent_confusions"] = sorted(
        frequent_confusions,
        key=lambda item: (-item["count"], item["actual"], item["predicted"]),
    )[:10]
    weak_labels = [
        label
        for label, values in per_label.items()
        if values["support"] and values["f1_score"] < 0.5
    ]
    metrics["weak_labels"] = weak_labels
    metrics["confidence"] = confidence_metrics
    return metrics, matrix, predictions


def build_error_rows(model_name, rows, y_true, records, threshold):
    errors = []
    for row, expected, record in zip(rows, y_true, records):
        predicted = (
            record["predicted_label"]
            if record["confidence"] >= threshold
            else UNKNOWN_LABEL
        )
        if predicted == expected:
            continue
        is_rejection = predicted == UNKNOWN_LABEL
        errors.append(
            {
                "model": model_name,
                "input_example": row["token"],
                "context": row["context"],
                "expected_label": expected,
                "predicted_label": predicted,
                "confidence": round(record["confidence"], 6),
                "error_category": (
                    "low_confidence_rejection" if is_rejection else "label_confusion"
                ),
                "possible_improvement": (
                    "Add representative examples and review the confidence "
                    "threshold using validation data."
                    if is_rejection
                    else "Review confusing label pairs and add discriminative "
                    "examples with varied context."
                ),
            }
        )
    return errors


def evaluate_unknown_rows(model, metadata, rows, threshold, thresholds=DEFAULT_THRESHOLDS):
    records = predict_rows(model, metadata, rows)
    by_category = {
        category: {"examples": 0, "rejected": 0, "rejection_rate": None}
        for category in UNKNOWN_CATEGORIES
    }
    false_accepts = []
    total_rejected = 0
    for row, record in zip(rows, records):
        predicted = (
            record["predicted_label"]
            if record["confidence"] >= threshold
            else UNKNOWN_LABEL
        )
        outcome = by_category[row["category"]]
        outcome["examples"] += 1
        if predicted == UNKNOWN_LABEL:
            outcome["rejected"] += 1
            total_rejected += 1
        else:
            false_accepts.append(
                {
                    "token": row["token"],
                    "context": row["context"],
                    "category": row["category"],
                    "predicted_label": predicted,
                    "confidence": round(record["confidence"], 6),
                }
            )
    for outcome in by_category.values():
        if outcome["examples"]:
            outcome["rejection_rate"] = outcome["rejected"] / outcome["examples"]
    threshold_curve = []
    for confidence_threshold in thresholds:
        rejected = sum(
            record["confidence"] < confidence_threshold for record in records
        )
        threshold_curve.append(
            {
                "threshold": float(confidence_threshold),
                "rejected": rejected,
                "examples": len(rows),
                "rejection_rate": rejected / len(rows) if rows else None,
            }
        )
    return {
        "status": "evaluated" if rows else "not_available",
        "examples": len(rows),
        "rejected": total_rejected,
        "rejection_rate": total_rejected / len(rows) if rows else None,
        "by_category": by_category,
        "threshold_curve": threshold_curve,
        "false_accepts": false_accepts,
    }

