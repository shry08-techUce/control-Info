from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .label_taxonomy import (
        CORE_SUPPORTED_LABELS,
        LABEL_NAME_PATTERN,
        MIN_EXAMPLES_PER_LABEL,
        SUPPORTED_LABELS,
        UNKNOWN_LABEL,
        load_registered_labels,
    )
else:
    from label_taxonomy import (
        CORE_SUPPORTED_LABELS,
        LABEL_NAME_PATTERN,
        MIN_EXAMPLES_PER_LABEL,
        SUPPORTED_LABELS,
        UNKNOWN_LABEL,
        load_registered_labels,
    )


REQUIRED_DATA_COLUMNS = {"token", "context", "label", "source"}
REQUIRED_LABEL_COLUMNS = {
    "label_id",
    "label_name",
    "description",
    "status",
}
VALID_SPLITS = {"train", "validation", "test"}


@dataclass
class DatasetValidation:
    rows: list[dict[str, str]]
    active_labels: list[str]
    class_counts: dict[str, int]
    errors: list[str]
    warnings: list[str]
    duplicate_count: int
    split_counts: dict[str, int]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _read_csv(path: Path) -> tuple[list[dict[str, str]], set[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), set(reader.fieldnames)


def example_fingerprint(token: str, context: str) -> str:
    normalized = f"{normalize_fingerprint_text(token)}\0{normalize_fingerprint_text(context)}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def text_fingerprint(value: str) -> str:
    return hashlib.sha256(
        normalize_fingerprint_text(value).encode("utf-8")
    ).hexdigest()


def normalize_fingerprint_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def validate_dataset(
    dataset_path: Path,
    label_path: Path,
    *,
    training_only: bool = False,
) -> DatasetValidation:
    errors: list[str] = []
    warnings: list[str] = []
    counts = {label: 0 for label in SUPPORTED_LABELS}
    try:
        data_rows, data_columns = _read_csv(dataset_path)
        label_rows, label_columns = _read_csv(label_path)
    except (FileNotFoundError, ValueError) as error:
        return DatasetValidation([], [], counts, [str(error)], [], 0, {})

    missing_data_columns = REQUIRED_DATA_COLUMNS - data_columns
    missing_label_columns = REQUIRED_LABEL_COLUMNS - label_columns
    if missing_data_columns:
        errors.append(f"Missing dataset columns: {sorted(missing_data_columns)}")
    if missing_label_columns:
        errors.append(f"Missing label columns: {sorted(missing_label_columns)}")
    if errors:
        return DatasetValidation([], [], counts, errors, [], 0, {})

    seen_registry_names: set[str] = set()
    seen_registry_ids: set[str] = set()
    active_labels: set[str] = set()
    for line, row in enumerate(label_rows, start=2):
        label_name = (row.get("label_name") or "").strip()
        label_id = (row.get("label_id") or "").strip()
        status = (row.get("status") or "").strip().lower()
        if not label_name or not label_id or not status:
            errors.append(
                f"Label registry row {line} is missing an id, name, or status"
            )
            continue
        key = label_name.casefold()
        if key in seen_registry_names:
            errors.append(f"Duplicate label registry entry: {label_name}")
        seen_registry_names.add(key)
        if label_id in seen_registry_ids:
            errors.append(f"Duplicate label registry id: {label_id}")
        seen_registry_ids.add(label_id)
        if status == "active":
            active_labels.add(label_name)

    missing_labels = set(CORE_SUPPORTED_LABELS) - active_labels
    if missing_labels:
        errors.append(
            f"Supported labels missing or inactive in registry: {sorted(missing_labels)}"
        )
    unexpected_labels = active_labels - set(CORE_SUPPORTED_LABELS) - {UNKNOWN_LABEL}
    invalid_extensions = {
        label for label in unexpected_labels if not LABEL_NAME_PATTERN.fullmatch(label)
    }
    if UNKNOWN_LABEL in active_labels or invalid_extensions:
        errors.append(
            "Registry contains invalid active labels: "
            f"{sorted(invalid_extensions | ({UNKNOWN_LABEL} & active_labels))}"
        )
    allowed_labels = set(load_registered_labels(label_path))
    counts = {label: 0 for label in allowed_labels}

    seen_examples: set[tuple[str, str]] = set()
    valid_rows: list[dict[str, str]] = []
    duplicate_count = 0
    split_counts = {split: 0 for split in VALID_SPLITS}
    has_split_column = "split" in data_columns
    for line, row in enumerate(data_rows, start=2):
        example = {
            column: (row.get(column) or "").strip()
            for column in REQUIRED_DATA_COLUMNS
        }
        split = (row.get("split") or "").strip().lower() if has_split_column else ""
        if has_split_column:
            example["split"] = split
        missing_values = sorted(
            column for column, value in example.items() if not value
        )
        if missing_values:
            errors.append(
                f"Dataset row {line} has missing values: {missing_values}"
            )
            continue
        if has_split_column:
            if split not in VALID_SPLITS:
                errors.append(
                    f"Dataset row {line} has invalid split '{split}'; "
                    f"expected one of {sorted(VALID_SPLITS)}"
                )
                continue
            split_counts[split] += 1

        label = example["label"]
        if label == UNKNOWN_LABEL or label not in allowed_labels:
            errors.append(f"Dataset row {line} has unsupported label: {label}")
            continue
        if label not in active_labels:
            errors.append(f"Dataset row {line} uses inactive label: {label}")
            continue

        identity = (
            example["token"].casefold(),
            " ".join(example["context"].split()).casefold(),
        )
        if identity in seen_examples:
            duplicate_count += 1
            errors.append(
                f"Dataset row {line} duplicates token/context used by another row"
            )
            continue

        seen_examples.add(identity)
        if not training_only or not has_split_column or split == "train":
            valid_rows.append(example)
            counts[label] += 1

    represented_labels = [label for label, count in counts.items() if count]
    if len(represented_labels) < 2:
        errors.append(
            "At least two supported labels need examples in the selected data"
        )
    if not valid_rows:
        selection = "training split" if training_only and has_split_column else "dataset"
        errors.append(f"No valid examples found in the {selection}")

    for label in allowed_labels:
        count = counts[label]
        if count < MIN_EXAMPLES_PER_LABEL:
            warnings.append(
                f"{label}: only {count} training examples "
                f"(recommended minimum {MIN_EXAMPLES_PER_LABEL})"
            )

    return DatasetValidation(
        rows=valid_rows,
        active_labels=sorted(active_labels),
        class_counts=counts,
        errors=errors,
        warnings=warnings,
        duplicate_count=duplicate_count,
        split_counts=split_counts if has_split_column else {},
    )
