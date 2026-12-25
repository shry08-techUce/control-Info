
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

DATASET_FILE = ROOT / "dataset" / "og_token_dataset.csv"
LABEL_FILE = ROOT / "dataset" / "labels.csv"

REQUIRED_DATA_COLUMNS = {"token", "context", "label", "source"}
REQUIRED_LABEL_COLUMNS = {
    "label_id", "label_name", "description", "status"
}


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")

        return list(reader), set(reader.fieldnames)


def main():
    print("\n========== OG DATASET VALIDATOR ==========\n")

    try:
        rows, data_columns = load_csv(DATASET_FILE)
        label_rows, label_columns = load_csv(LABEL_FILE)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        raise SystemExit(1)

    errors = []
    warnings = []

    # Check required columns
    missing_columns = REQUIRED_DATA_COLUMNS - data_columns
    missing_label_columns = REQUIRED_LABEL_COLUMNS - label_columns

    if missing_columns:
        errors.append(f"Missing dataset columns: {missing_columns}")

    if missing_label_columns:
        errors.append(f"Missing label columns: {missing_label_columns}")

    if errors:
        for error in errors:
            print("ERROR:", error)
        raise SystemExit(1)

    # Read active labels
    active_labels = {
        row["label_name"].strip()
        for row in label_rows
        if row["status"].strip().lower() == "active"
    }

    if not active_labels:
        errors.append("No active labels found in labels.csv")

    # Check examples
    counts = Counter()
    seen = set()
    duplicates = 0

    for index, row in enumerate(rows, start=2):
        token = (row.get("token") or "").strip()
        context = (row.get("context") or "").strip()
        label = (row.get("label") or "").strip()
        source = (row.get("source") or "").strip()

        if not token or not context or not label:
            errors.append(f"Row {index}: missing token, context or label")
            continue

        if label not in active_labels:
            errors.append(
                f"Row {index}: label '{label}' is not active in labels.csv"
            )

        key = (token.lower(), context.lower(), label)

        if key in seen:
            duplicates += 1
        else:
            seen.add(key)

        counts[label] += 1

        if not source:
            warnings.append(f"Row {index}: source is empty")

    # Check categories with insufficient examples
    for label in sorted(active_labels):
        count = counts[label]

        if count == 0:
            warnings.append(f"{label}: no training examples")
        elif count < 10:
            warnings.append(f"{label}: only {count} examples; add more")

    print("Total examples:", len(rows))
    print("Active labels:", len(active_labels))
    print("Duplicate examples:", duplicates)

    print("\n---------- LABEL DISTRIBUTION ----------")

    for label in sorted(active_labels):
        print(f"{label:25} {counts[label]}")

    print("\n---------- WARNINGS ----------")

    if warnings:
        for warning in warnings:
            print("WARNING:", warning)
    else:
        print("No warnings.")

    print("\n---------- ERRORS ----------")

    if errors:
        for error in errors:
            print("ERROR:", error)
    else:
        print("No errors.")

    print("\n=========================================")

    if errors:
        print("DATASET VALIDATION FAILED")
        raise SystemExit(1)

    if len(active_labels) < 2:
        print("At least two active labels are required.")
        raise SystemExit(1)

    if not rows:
        print("Dataset is empty.")
        raise SystemExit(1)

    print("DATASET VALIDATION PASSED")


if __name__ == "__main__":
    main()
